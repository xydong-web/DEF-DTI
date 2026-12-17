#!/usr/bin/env python3
"""Tier 2-B (Major 7): Inference-only Figure 7 unrelated/cross-target ligand IG negative control.
Reuses exact Figure 7 checkpoints (12 models) and protein_tokens_with_specials.pt.
Tests AChE (Gene::43), JAK2 (Gene::3717), and PPARG (Gene::5468) with:
- True co-crystallized ligand(s)
- Cross-target unrelated organic AD drugs
- Confirmed Hetionet fold-matched negative compounds
Quantifies Tyr133/Tyr337/Tyr931 rank stability, top-10 Jaccard, Spearman/Pearson correlation,
contact enrichment@10 / precision@10 / AUROC for true vs unrelated vs differential IG.
"""
from __future__ import annotations
import gc, json, sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DEFDTI_WORK_ROOT", "."))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from smhdti.data.datasets import PrecomputedMultimodalDataset
from smhdti.cli.model_kwargs import build_task_conditioned_moe_kwargs
from smhdti.cli.predict_multitask import adapt_init_state_for_multitask_model
from smhdti.models.task_conditioned_moe import TaskConditionedMoEPairModel
from smhdti.utils import load_yaml
from export_residue_attribution_from_model import _binary_logit_tensor_for_batch

F7 = ROOT / "outputs/reports/residue_attribution/figure7_current_model_20261114"
OUT = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results"))) / "tier2_b_fig7_negctrl.json"
SEEDS = (42, 43, 44)


def integrated_gradient(fn, x, base, n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    total = torch.zeros_like(x)
    delta = x - base
    for alpha, weight in zip((nodes + 1) / 2, weights / 2):
        v = (base + float(alpha) * delta).detach().requires_grad_(True)
        g = torch.autograd.grad(fn(v), v)[0]
        total += float(weight) * g.detach()
    return total


def eval_contact_metrics(struct_df: pd.DataFrame, scores_by_ordinal: dict[int, float], key_resseqs: list[int]):
    s = struct_df.copy()
    s["score"] = s["ordinal"].map(scores_by_ordinal).astype(float)
    s = s.dropna(subset=["score"]).sort_values("score", ascending=False).reset_index(drop=True)
    s["rank"] = np.arange(1, len(s) + 1)
    y = (s["min_ligand_distance"].to_numpy(dtype=float) <= 5.0).astype(int)
    bg = float(y.mean())
    top10_hits = int(y[:10].sum())
    p10 = top10_hits / 10.0
    ef10 = p10 / bg if bg > 0 else 0.0
    auroc = float(roc_auc_score(y, s["score"].to_numpy(dtype=float))) if len(np.unique(y)) == 2 else None
    top10_res = [f"{r.resname}{int(r.resseq)}" for r in s.head(10).itertuples()]
    key_info = {}
    for kr in key_resseqs:
        sub = s[s["resseq"] == kr]
        if len(sub):
            row = sub.iloc[0]
            key_info[f"{row.resname}{int(row.resseq)}"] = {
                "rank": int(row["rank"]),
                "score": round(float(row["score"]), 6),
                "min_dist_A": round(float(row["min_ligand_distance"]), 3),
            }
    return {
        "n_scored": int(len(s)),
        "n_contacts_5A": int(y.sum()),
        "top10_hits": top10_hits,
        "precision_at_10": round(p10, 4),
        "enrichment_at_10": round(ef10, 4),
        "contact_auroc": round(auroc, 4) if auroc is not None else None,
        "top10_residues": top10_res,
        "key_residues": key_info,
    }


def compute_ig_for_pairs(target_pid: str, fold: int, mol_rows: pd.DataFrame, token_data: dict, device: torch.device):
    td = token_data[target_pid]
    h = td["hidden"].to(device)
    pos = td["residue_positions"].to(device)
    N = int(td["valid_tokens"])
    tokens = h[pos]
    x = h.mean(0, keepdim=True)
    base = x - tokens.sum(0, keepdim=True) / N

    scores_acc = {str(mid): np.zeros(len(pos), dtype=np.float64) for mid in mol_rows["molecule_id"].astype(str)}
    logits_acc = {str(mid): [] for mid in mol_rows["molecule_id"].astype(str)}
    rel_err_max = 0.0

    for seed in SEEDS:
        name = f"hetionet_drug_coldstart_fold{fold}_pair_only_trainseed{seed}"
        cfgp = ROOT / f"configs/generated/defdti_checkpoint_20261101/{name}.yaml"
        ckpt = ROOT / f"outputs/reports/defdti_checkpoint_20261101/models/{name}/multitask_best.pt"
        cfg = load_yaml(cfgp)
        ds = PrecomputedMultimodalDataset(
            manifest_path=None,
            frame=mol_rows.reset_index(drop=True),
            smiles_store=ROOT / cfg["smiles_store"],
            text_store=ROOT / cfg["text_store"],
            protein_store=ROOT / cfg["protein_store"],
            hta_store=None,
        )
        model = TaskConditionedMoEPairModel(**build_task_conditioned_moe_kwargs(cfg))
        state = adapt_init_state_for_multitask_model(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        for param in model.parameters():
            if not isinstance(param, torch.nn.parameter.UninitializedParameter):
                param.requires_grad_(False)

        for idx in range(len(ds)):
            mid = str(mol_rows.iloc[idx]["molecule_id"])
            batch = ds.collate([ds[idx]])
            def fn(v):
                return _binary_logit_tensor_for_batch(model, batch, device, protein_embedding=v)
            with torch.no_grad():
                z = float(fn(x)); z0 = float(fn(base))
            last = None
            for n in (64, 128, 256):
                g = integrated_gradient(fn, x, base, n)
                sc = (tokens * g / N).sum(-1).detach().cpu().numpy()
                residual = float(sc.sum() - (z - z0))
                rel = abs(residual) / max(abs(z - z0), 1.0)
                last = (n, sc, rel)
                if rel <= 0.01:
                    break
            n, sc, rel = last
            rel_err_max = max(rel_err_max, rel)
            scores_acc[mid] += sc / len(SEEDS)
            logits_acc[mid].append(z)
        print(f"[Tier2B] target={target_pid} fold={fold} seed={seed} done ({len(ds)} ligs, max_rel={rel_err_max:.4f})", flush=True)
        del model, state, ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return scores_acc, {k: float(np.mean(v)) for k, v in logits_acc.items()}, rel_err_max


def run_target_block(label: str, case_id: str, target_pid: str, fold: int, true_mid: str,
                     decoy_mids: list[tuple[str, str]], key_resseqs: list[int],
                     ad_manifest: pd.DataFrame, struct_all: pd.DataFrame, token_data: dict, device: torch.device):
    rows = []
    want_mids = [true_mid] + [m for m, _ in decoy_mids]
    name_map = {true_mid: f"TRUE_{label}"}
    for m, nm in decoy_mids:
        name_map[m] = nm

    for m in want_mids:
        sub = ad_manifest[(ad_manifest["molecule_id"].astype(str) == m) & (ad_manifest["protein_id"].astype(str) == target_pid)]
        if len(sub) == 1:
            rows.append(sub.iloc[0].to_dict())

    tf = pd.read_parquet(ROOT / f"data/processed/hetionet/splits/drug_coldstart/test_fold_{fold}.parquet")
    negs = tf[(tf["protein_id"].astype(str) == target_pid) & (tf["label"] == 0)]
    neg_mids = sorted(set(negs["molecule_id"].astype(str).tolist()) - set(want_mids))
    rng = np.random.default_rng(20261215 + fold)
    if len(neg_mids) > 5:
        chosen_negs = sorted(rng.choice(neg_mids, size=5, replace=False).tolist())
    else:
        chosen_negs = neg_mids
    for nm in chosen_negs:
        sub = negs[negs["molecule_id"].astype(str) == nm].iloc[0].to_dict()
        rows.append(sub)
        name_map[nm] = f"HetNeg_{nm.split('::')[-1]}"

    mol_rows = pd.DataFrame(rows)
    for col, default in [("has_text", 1.0), ("has_real_text", 1.0), ("has_hta", 0.0), ("has_real_hta", 0.0),
                         ("has_structure", 0.0), ("target_mask", 0.0), ("sample_weight", 1.0),
                         ("source_dataset", "hetionet"), ("dataset_name", "hetionet"),
                         ("task_type", "binary_cls"), ("measurement_type", "binary")]:
        if col not in mol_rows.columns:
            mol_rows[col] = default
        else:
            mol_rows[col] = mol_rows[col].fillna(default)

    scores_acc, logits_mean, rel_err_max = compute_ig_for_pairs(target_pid, fold, mol_rows, token_data, device)

    struct_df = struct_all[(struct_all["case_id"] == case_id) & (struct_all["method"] == "integrated_gradients")][
        ["resseq", "ordinal", "resname", "min_ligand_distance"]
    ].drop_duplicates().copy()

    true_vec = scores_acc[true_mid]
    true_map = {i + 1: float(v) for i, v in enumerate(true_vec)}
    true_eval = eval_contact_metrics(struct_df, true_map, key_resseqs)
    true_top10 = set(true_eval["top10_residues"])

    decoy_reports = []
    decoy_vecs = []
    for mid in mol_rows["molecule_id"].astype(str).tolist():
        if mid == true_mid:
            continue
        vec = scores_acc[mid]
        decoy_vecs.append(vec)
        dmap = {i + 1: float(v) for i, v in enumerate(vec)}
        deval = eval_contact_metrics(struct_df, dmap, key_resseqs)
        d_top10 = set(deval["top10_residues"])
        jacc = len(true_top10 & d_top10) / max(len(true_top10 | d_top10), 1)
        decoy_reports.append({
            "molecule_id": mid,
            "name": name_map[mid],
            "is_hetionet_neg": name_map[mid].startswith("HetNeg_"),
            "pair_logit": round(logits_mean[mid], 4),
            "spearman_vs_true": round(float(spearmanr(true_vec, vec)[0]), 4),
            "pearson_vs_true": round(float(pearsonr(true_vec, vec)[0]), 4),
            "top10_jaccard_vs_true": round(float(jacc), 4),
            **deval,
        })

    mean_decoy_vec = np.mean(np.vstack(decoy_vecs), axis=0)
    diff_vec = true_vec - mean_decoy_vec
    mean_decoy_eval = eval_contact_metrics(struct_df, {i + 1: float(v) for i, v in enumerate(mean_decoy_vec)}, key_resseqs)
    diff_eval = eval_contact_metrics(struct_df, {i + 1: float(v) for i, v in enumerate(diff_vec)}, key_resseqs)

    return {
        "label": label,
        "case_id": case_id,
        "target_pid": target_pid,
        "fold": fold,
        "true_molecule_id": true_mid,
        "true_pair_logit": round(logits_mean[true_mid], 4),
        "max_ig_completeness_rel_err": round(rel_err_max, 5),
        "true_ligand": true_eval,
        "mean_unrelated_decoy": {
            "n_decoys": len(decoy_vecs),
            "mean_decoy_logit": round(float(np.mean([d["pair_logit"] for d in decoy_reports])), 4),
            "mean_spearman_vs_true": round(float(np.mean([d["spearman_vs_true"] for d in decoy_reports])), 4),
            "mean_pearson_vs_true": round(float(np.mean([d["pearson_vs_true"] for d in decoy_reports])), 4),
            "mean_top10_jaccard_vs_true": round(float(np.mean([d["top10_jaccard_vs_true"] for d in decoy_reports])), 4),
            "mean_decoy_enrichment_at_10": round(float(np.mean([d["enrichment_at_10"] for d in decoy_reports])), 4),
            "mean_decoy_precision_at_10": round(float(np.mean([d["precision_at_10"] for d in decoy_reports])), 4),
            "mean_decoy_contact_auroc": round(float(np.mean([d["contact_auroc"] for d in decoy_reports if d["contact_auroc"] is not None])), 4),
            "averaged_decoy_profile_eval": mean_decoy_eval,
        },
        "ligand_differential_ig_true_minus_decoy_mean": diff_eval,
        "individual_decoys": decoy_reports,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Tier 2-B device:", device, flush=True)
    token_data = torch.load(F7 / "protein_tokens_with_specials.pt", map_location="cpu", weights_only=False)
    ad_manifest = pd.read_parquet(ROOT / "outputs/reports/manuscript_provenance_recovery_v1/ad_case/ad_panel_candidate_manifest.parquet")
    struct_all = pd.read_csv(F7 / "residue_contact_attribution.csv")

    ache_decoys = [
        ("Compound::DB08877", "Ruxolitinib"),
        ("Compound::DB01132", "Pioglitazone"),
        ("Compound::DB00887", "Bumetanide"),
        ("Compound::DB00331", "Metformin"),
        ("Compound::DB01043", "Memantine"),
        ("Compound::DB11842", "Masitinib"),
    ]
    jak2_decoys = [
        ("Compound::DB00843", "Donepezil"),
        ("Compound::DB00674", "Galantamine"),
        ("Compound::DB00989", "Rivastigmine"),
        ("Compound::DB01043", "Memantine"),
        ("Compound::DB01132", "Pioglitazone"),
        ("Compound::DB00887", "Bumetanide"),
        ("Compound::DB00331", "Metformin"),
    ]
    pparg_decoys = [
        ("Compound::DB00843", "Donepezil"),
        ("Compound::DB00674", "Galantamine"),
        ("Compound::DB00989", "Rivastigmine"),
        ("Compound::DB01043", "Memantine"),
        ("Compound::DB08877", "Ruxolitinib"),
        ("Compound::DB00887", "Bumetanide"),
    ]

    blocks = [
        run_target_block("Donepezil_AChE_6O4W", "Donepezil__ACHE__6O4W__E20A604", "Gene::43", 0, "Compound::DB00843",
                         ache_decoys, [133, 337, 86, 203, 286, 334, 447], ad_manifest, struct_all, token_data, device),
        run_target_block("Galantamine_AChE_4EY6", "Galantamine__ACHE__4EY6__GNTA604", "Gene::43", 1, "Compound::DB00674",
                         ache_decoys, [133, 337, 86, 203, 286, 334, 447], ad_manifest, struct_all, token_data, device),
        run_target_block("Ruxolitinib_JAK2_6VGL", "Ruxolitinib__JAK2__6VGL__RXTA1201", "Gene::3717", 7, "Compound::DB08877",
                         jak2_decoys, [931, 930, 932, 882, 929, 983, 994], ad_manifest, struct_all, token_data, device),
        run_target_block("Pioglitazone_PPARG_5Y2O", "Pioglitazone__PPARG__5Y2O__8N6A501", "Gene::5468", 4, "Compound::DB01132",
                         pparg_decoys, [285, 288, 289, 323, 326, 364, 449, 473], ad_manifest, struct_all, token_data, device),
    ]
    out = {"device": str(device), "targets": blocks}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
