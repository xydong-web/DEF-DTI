#!/usr/bin/env python3
"""Recompute a fixed eight-complex audit using the current held-out pair models.

IG explains the protein-embedding input to the pair pathway, conditional on the
frozen molecular views. Special-token contribution and pooling denominator are
held fixed. Structural distances are joined only after all residue scores exist.
"""
from __future__ import annotations
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)
import numpy as np
import pandas as pd
import torch
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from smhdti.encoders.hf_backbones import EncoderConfig, HFSequenceEncoder
from smhdti.encoders.precomputed import parse_embedding_store_payload
from smhdti.data.datasets import PrecomputedMultimodalDataset
from smhdti.cli.model_kwargs import build_task_conditioned_moe_kwargs
from smhdti.cli.predict_multitask import adapt_init_state_for_multitask_model
from smhdti.models.task_conditioned_moe import TaskConditionedMoEPairModel
from smhdti.utils import load_yaml
from export_residue_attribution_from_model import _binary_logit_tensor_for_batch

OUT = ROOT / "outputs/reports/residue_attribution/figure7_current_model_20261114"
CASES = ROOT / "configs/analysis/residue_attribution_expanded_screened_cases.csv"
MAP = ROOT / "configs/analysis/residue_attribution_expanded_screened_map.csv"
OLD = ROOT / "outputs/reports/residue_attribution/optimized_full_20260526_screened8_v4/structural_validation/residue_contact_attribution.csv"
FOLDS = {"Compound::DB00843": 0, "Compound::DB00674": 1,
         "Compound::DB01132": 4, "Compound::DB08877": 7}
SEEDS = (42, 43, 44)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def load_store(path):
    return parse_embedding_store_payload(torch.load(path, map_location="cpu", weights_only=False))[0]

def integrated_gradient(fn, x, base, n):
    # Gauss-Legendre quadrature; sum of signed contributions must reconstruct
    # f(input)-f(baseline), with no positive-clipping or contact-label selection.
    nodes, weights = np.polynomial.legendre.leggauss(n)
    total = torch.zeros_like(x)
    delta = x - base
    for alpha, weight in zip((nodes + 1) / 2, weights / 2):
        v = (base + float(alpha) * delta).detach().requires_grad_(True)
        g = torch.autograd.grad(fn(v), v)[0]
        total += float(weight) * g.detach()
    return total

def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    cases = pd.read_csv(CASES)
    pairs = cases[["molecule_id", "protein_id"]].drop_duplicates().reset_index(drop=True)
    # Repeated structures of a pair use the same prediction and attribution.
    assert len(cases) == 8 and len(pairs) == 4
    proteins = pd.read_parquet(ROOT / "data/processed/hetionet/proteins.parquet")
    proteins = proteins.set_index("protein_id")
    stored = load_store(ROOT / "outputs/precomputed_public_v16b/protein.pt")
    tok_path = OUT / "protein_tokens_with_specials.pt"
    encoder_name = ROOT / "third_party/hf_models/facebook__esm2_t33_650M_UR50D"
    token_data = {}
    if tok_path.exists():
        token_data = torch.load(tok_path, map_location="cpu", weights_only=False)
    else:
        enc = HFSequenceEncoder(EncoderConfig(str(encoder_name), 1024, local_files_only=True))
        enc.model.to(device).eval()
        for pid in pairs.protein_id.unique():
            seq = str(proteins.loc[pid, "protein_sequence"])
            t = enc.tokenizer([seq], padding=True, truncation=True, max_length=1024, return_tensors="pt")
            t = {k: v.to(device) for k,v in t.items()}
            with torch.no_grad(): h = enc.model(**t).last_hidden_state[0].float().cpu()
            ids = t["input_ids"][0].cpu()
            valid = t["attention_mask"][0].cpu().bool()
            special = torch.tensor([int(v) in enc.tokenizer.all_special_ids for v in ids])
            pos = torch.where(valid & ~special)[0]
            text = enc.tokenizer.convert_ids_to_tokens(ids[pos].tolist())
            assert "".join(text) == seq[:len(pos)], (pid, "residue/token mismatch")
            token_data[pid] = dict(hidden=h[valid], residue_positions=pos, sequence=seq,
                                   valid_tokens=int(valid.sum()), encoded_residues=len(pos))
            print("ENCODED", pid, len(seq), len(pos), flush=True)
        torch.save(token_data, tok_path)
        del enc
        gc.collect(); torch.cuda.empty_cache()
    # Audit exact input reconstruction before opening any structural labels.
    pool_audit = []
    for pid, data in token_data.items():
        orig = stored[pid].float().reshape(-1)
        mean = data["hidden"].mean(0)
        err = float((orig - mean).abs().max())
        cosine = float(torch.nn.functional.cosine_similarity(orig[None], mean[None]))
        pool_audit.append(dict(protein_id=pid, sequence_length=len(data["sequence"]),
                               encoded_residues=data["encoded_residues"],
                               max_abs_pooled_difference=err, cosine_similarity=cosine))
        assert err < 2e-3 and cosine > 0.99999, (pid, err, cosine, "training-input mismatch")
    write_json("pooling_audit.json", pool_audit)
    all_seed_rows, provenance, pred_audit = [], [], []
    for _, pair in pairs.iterrows():
        mid, pid = str(pair.molecule_id), str(pair.protein_id)
        fold = FOLDS[mid]
        # No queried drug is in the fold's supervised TRAIN or VALID.
        for split in ("train", "valid"):
            f = pd.read_parquet(ROOT / f"data/processed/hetionet/splits/drug_coldstart/{split}_fold_{fold}.parquet", columns=["molecule_id"])
            assert mid not in set(f.molecule_id), (mid, fold, split)
        d = token_data[pid]
        N = d["valid_tokens"]
        tokens = d["hidden"][d["residue_positions"]].to(device)
        x = stored[pid].to(device).float().reshape(1, -1)
        # Baseline zeroes residue embeddings, keeps CLS/EOS and any numerical
        # reconstruction residual fixed, and reconstructs the original x exactly.
        base = x - tokens.sum(0, keepdim=True) / N
        # Manifest metadata must match the current AD-panel inference exactly.
        frame = pd.read_parquet(ROOT / "outputs/reports/manuscript_provenance_recovery_v1/ad_case/ad_panel_candidate_manifest.parquet")
        frame = frame.loc[(frame.molecule_id.astype(str)==mid)&(frame.protein_id.astype(str)==pid)].copy()
        assert len(frame)==1, (mid,pid,"registered inference manifest")
        for seed in SEEDS:
            name = f"hetionet_drug_coldstart_fold{fold}_pair_only_trainseed{seed}"
            cfgp = ROOT / f"configs/generated/scrdti_revision_20261101/{name}.yaml"
            ckpt = ROOT / f"outputs/reports/scrdti_revision_20261101/models/{name}/multitask_best.pt"
            cfg = load_yaml(cfgp)
            ds = PrecomputedMultimodalDataset(manifest_path=None, frame=frame,
                smiles_store=ROOT / cfg["smiles_store"], text_store=ROOT / cfg["text_store"],
                protein_store=ROOT / cfg["protein_store"], hta_store=None)
            batch = ds.collate([ds[0]])
            model = TaskConditionedMoEPairModel(**build_task_conditioned_moe_kwargs(cfg))
            state = adapt_init_state_for_multitask_model(torch.load(ckpt, map_location="cpu", weights_only=False))
            model.load_state_dict(state, strict=True)
            model.to(device).eval()
            for param in model.parameters():
                if not isinstance(param, torch.nn.parameter.UninitializedParameter):
                    param.requires_grad_(False)
            def fn(v):
                return _binary_logit_tensor_for_batch(model, batch, device, protein_embedding=v)
            with torch.no_grad():
                z = float(fn(x)); z0 = float(fn(base))
                z_store = float(_binary_logit_tensor_for_batch(model, batch, device))
            assert abs(z-z_store) < 1e-6
            # Increase quadrature only by numerical completeness, never contacts.
            last = None
            for n in (64,128,256):
                g = integrated_gradient(fn, x, base, n)
                scores = (tokens * g / N).sum(-1).detach().cpu().numpy()
                residual = float(scores.sum() - (z-z0))
                rel = abs(residual) / max(abs(z-z0), 1.0)
                last=(n,scores,residual,rel)
                if rel <= 0.01: break
            n,scores,residual,rel = last
            assert rel <= 0.01, (name, "IG completeness", rel)
            v=x.detach().clone().requires_grad_(True)
            gx=torch.autograd.grad(fn(v),v)[0].detach()
            grad_scores=(tokens*gx/N).sum(-1).cpu().numpy()
            pred_audit.append(dict(molecule_id=mid,protein_id=pid,fold=fold,seed=seed,
                pair_logit=z,baseline_logit=z0,ig_steps=n,ig_sum=float(scores.sum()),
                completeness_residual=residual,completeness_relative_error=rel,
                original_forward_logit=z_store,strict_checkpoint_load=True))
            for method, values in (("integrated_gradients",scores),("gradient_x_input",grad_scores)):
                all_seed_rows.extend(dict(molecule_id=mid,protein_id=pid,fold=fold,seed=seed,
                    ordinal=int(i+1),method=method,attribution_score=float(val)) for i,val in enumerate(values))
            provenance.append(dict(molecule_id=mid,protein_id=pid,fold=fold,seed=seed,
                config=str(cfgp.relative_to(ROOT)),config_sha256=sha(cfgp),
                checkpoint=str(ckpt.relative_to(ROOT)),checkpoint_sha256=sha(ckpt)))
            print("ATTRIBUTED",mid,pid,seed,z,n,rel,flush=True)
            del model, state, ds, batch
            gc.collect(); torch.cuda.empty_cache()
    seed_frame=pd.DataFrame(all_seed_rows)
    seed_frame.to_csv(OUT/"seed_residue_scores.csv",index=False)
    pred=pd.DataFrame(pred_audit);pred.to_csv(OUT/"prediction_and_completeness_audit.csv",index=False)
    registered=pd.read_csv(ROOT / "outputs/reports/scrdti_revision_20261103/ad_panel/ad_panel_scores.csv")
    za=pred.groupby(["molecule_id","protein_id"],as_index=False).pair_logit.mean().merge(registered[["molecule_id","protein_id","z"]],on=["molecule_id","protein_id"],validate="one_to_one")
    za["absolute_difference"]=(za.pair_logit-za.z).abs()
    za.to_csv(OUT/"registered_prediction_reproduction.csv",index=False)
    assert len(za)==4 and za.absolute_difference.max()<1e-4, "current AD-panel pair logits not reproduced"
    avg=seed_frame.groupby(["molecule_id","protein_id","ordinal","method"],as_index=False).attribution_score.mean()
    avg.to_csv(OUT/"ensemble_all_sequence_scores.csv",index=False)
    # Only now load the pre-existing, fixed structural mapping and distances.
    old=pd.read_csv(OLD)
    structural_cols=[c for c in ["case_id","drug_name","target_name","chain_id","resseq","icode","resname","aa","ordinal","min_ligand_distance"] if c in old]
    structure=old[structural_cols].drop_duplicates()
    mapping=pd.read_csv(MAP)
    if "ordinal" not in structure:
        structure=structure.merge(mapping[["case_id","chain_id","resseq","ordinal"]].drop_duplicates(),on=["case_id","chain_id","resseq"],validate="one_to_one")
    structure=structure.merge(cases[["case_id","molecule_id","protein_id","pdb_id"]],on="case_id",validate="many_to_one")
    scored=structure.merge(avg,on=["molecule_id","protein_id","ordinal"],validate="many_to_many")
    assert scored.attribution_score.notna().all()
    scored["raw_attribution_score"]=scored.attribution_score
    scored["score_transform"]="signed_raw_seed_mean"
    scored.to_csv(OUT/"residue_contact_attribution.csv",index=False)
    metrics=[]; selected=[]
    for (case,method),g in scored.groupby(["case_id","method"],sort=False):
        g=g.sort_values(["attribution_score","ordinal"],ascending=[False,True],kind="stable").copy()
        for cutoff in (5.0,4.0):
            y=(g.min_ligand_distance.to_numpy()<=cutoff).astype(int)
            n=len(g);c=int(y.sum());k=min(10,n);hit=int(y[:k].sum())
            metrics.append(dict(case_id=case,pdb_id=g.pdb_id.iloc[0],drug_name=g.drug_name.iloc[0],target_name=g.target_name.iloc[0],
                method=method,cutoff_angstrom=cutoff,n_scored=n,n_contacts=c,background=c/n,top10_hits=hit,
                precision_at_10=hit/k,enrichment_at_10=(hit/k)/(c/n) if c else 0.0,
                contact_auroc=float(roc_auc_score(y,g.attribution_score)),contact_auprc=float(average_precision_score(y,g.attribution_score)),
                top_n_hits=int(y[:c].sum()),top_n_total=c,top_n_recall=float(y[:c].sum()/c),
                hypergeometric_p=float(hypergeom.sf(hit-1,n,c,k)),pair_id=g.molecule_id.iloc[0]+"|"+g.protein_id.iloc[0]))
        if method=="integrated_gradients":
            top=g.head(10).copy();top["attribution_rank"]=np.arange(1,len(top)+1)
            selected.append(top)
    metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/"case_metrics.csv",index=False)
    pd.concat(selected).to_csv(OUT/"top10_residues.csv",index=False)
    primary=metrics[(metrics.method=="integrated_gradients")&(metrics.cutoff_angstrom==5)]
    pmetric=primary.groupby("pair_id")[["enrichment_at_10","precision_at_10","contact_auroc"]].mean()
    pmetric.to_csv(OUT/"pair_metrics.csv")
    summary=dict(n_structures=8,n_unique_pairs=4,n_targets=3,seeds=list(SEEDS),
                 median_enrichment_at_10=float(primary.enrichment_at_10.median()),
                 median_precision_at_10=float(primary.precision_at_10.median()),
                 median_contact_auroc=float(primary.contact_auroc.median()),
                 n_structures_enrichment_above_one=int((primary.enrichment_at_10>1).sum()),
                 primary_contact_cutoff=5.0,secondary_contact_cutoff=4.0,
                 interpretation="current compound-held-out pair pathway; frozen encoders; contextual ESM embedding attribution",
                 inference_unit="four unique drug-target pairs; repeated structures are descriptive",
                 pooling_audit_passed=True,strict_checkpoint_load_passed=True,
                 max_completeness_relative_error=float(pred.completeness_relative_error.max()),
                 case_selection="fixed eight archived structures, selected previously; no new selection by outcomes")
    write_json("summary.json",summary)
    if (OUT/"FAILED.json").exists():
        (OUT/"FAILED.json").rename(OUT/"resolved_preflight_failure.json")
    write_json("provenance.json",dict(models=provenance,cases_sha256=sha(CASES),mapping_sha256=sha(MAP),
        old_structure_source_sha256=sha(OLD),source_script_sha256=sha(__file__),torch=torch.__version__,
        token_encoder=str(encoder_name),input_pooling="attention-mask mean including special tokens",
        attribution_baseline="zero residue states; CLS/EOS and numerical reconstruction residual held fixed",
        attribution_target="three-seed mean pair-level logit, z_pair; no gradient claims for HGB neighborhood or KGE"))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    try: run()
    except Exception as e:
        OUT.mkdir(parents=True,exist_ok=True)
        write_json("FAILED.json",dict(error=type(e).__name__,message=str(e)))
        raise
