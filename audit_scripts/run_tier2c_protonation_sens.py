#!/usr/bin/env python3
"""Tier 2-C (Major 4): Inference-only pH 7.4 protonation & tautomer sensitivity check.
Uses local offline MoLFormer-XL and MolT5-base in fused_s3_project/third_party/hf_models/
with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 local_files_only=True. Zero retraining.
Compares (1) neutral canonical isomeric SMILES (pipeline default),
(2) RDKit TautomerEnumerator canonical tautomer, and
(3) physiological pH 7.4 dominant protonation state (OpenBabel CorrectForPH(7.4) with biguanide monoprotonation +1)
on (A) the organic AD panel drugs x 12 targets and
(B) up to 100 ionizable compounds from Hetionet drug_coldstart fold0 test split.
"""
from __future__ import annotations
import gc, json, os, sys
import os
import shutil
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DEFDTI_WORK_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import subprocess
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
_BIGUANIDE_DIPROT = Chem.MolFromSmarts('[NH2+]=C([NX3])NC([NX3])=[NH2+]')
from smhdti.encoders.hf_backbones import EncoderConfig, HFSequenceEncoder
from smhdti.encoders.precomputed import parse_embedding_store_payload
from smhdti.data.datasets import PrecomputedMultimodalDataset
from smhdti.cli.model_kwargs import build_task_conditioned_moe_kwargs
from smhdti.cli.predict_multitask import adapt_init_state_for_multitask_model
from smhdti.models.task_conditioned_moe import TaskConditionedMoEPairModel
from smhdti.utils import load_yaml

OUT = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results"))) / "tier2_c_protonation_sens.json"
SEEDS = (42, 43, 44)


def canonical_neutral(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    uncharger = rdMolStandardize.Uncharger()
    mol = uncharger.uncharge(mol)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonical_tautomer(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(256)
    te.SetMaxTransforms(256)
    tmol = te.Canonicalize(mol)
    Chem.SanitizeMol(tmol)
    return Chem.MolToSmiles(tmol, canonical=True, isomericSmiles=True)


def protonate_ph74(smi: str) -> tuple[str, int]:
    """Generate physiological pH 7.4 dominant protomer via OpenBabel CLI (-p 7.4) with isolated
    LD_LIBRARY_PATH (avoiding libstdc++/libopenbabel ABI conflicts) and monoprotonated biguanide
    correction (metformin pKa1~12.4, pKa2~2.8 -> +1)."""
    neu = canonical_neutral(smi)
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    r = subprocess.run(
        [os.environ.get("OBABEL_BIN") or shutil.which("obabel") or "obabel", "-ismi", "-ocan", "-p", "7.4"],
        input=neu + "\n",
        capture_output=True,
        text=True,
        env=clean_env,
        timeout=15,
    )
    if r.returncode != 0 or not r.stdout.strip():
        return neu, 0
    psmi = r.stdout.strip().splitlines()[0].split()[0]
    rm = Chem.MolFromSmiles(psmi)
    if rm is None:
        return neu, 0
    if rm.HasSubstructMatch(_BIGUANIDE_DIPROT):
        rw = Chem.RWMol(rm)
        for match in rw.GetSubstructMatches(_BIGUANIDE_DIPROT):
            atom = rw.GetAtomWithIdx(match[-1])
            if atom.GetFormalCharge() == 1 and atom.GetTotalNumHs() >= 2:
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(atom.GetTotalNumHs() - 1)
                atom.SetNoImplicit(True)
        rm = rw.GetMol()
        try:
            Chem.SanitizeMol(rm)
        except Exception:
            return neu, 0
    out_smi = Chem.MolToSmiles(rm, canonical=True, isomericSmiles=True)
    net_q = sum(a.GetFormalCharge() for a in rm.GetAtoms())
    return out_smi, int(net_q)

@torch.no_grad()
def score_pairs_with_custom_embeddings(
    frame: pd.DataFrame,
    fold: int,
    smiles_map: dict[str, torch.Tensor],
    text_map: dict[str, torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    ens = np.zeros(len(frame), dtype=np.float64)
    mids = frame["molecule_id"].astype(str).tolist()
    for seed in SEEDS:
        name = f"hetionet_drug_coldstart_fold{fold}_pair_only_trainseed{seed}"
        cfgp = ROOT / f"configs/generated/defdti_checkpoint_20261101/{name}.yaml"
        ckpt = ROOT / f"outputs/reports/defdti_checkpoint_20261101/models/{name}/multitask_best.pt"
        cfg = load_yaml(cfgp)
        ds = PrecomputedMultimodalDataset(
            manifest_path=None,
            frame=frame.reset_index(drop=True),
            smiles_store=ROOT / cfg["smiles_store"],
            text_store=ROOT / cfg["text_store"],
            protein_store=ROOT / cfg["protein_store"],
            hta_store=None,
        )
        model = TaskConditionedMoEPairModel(**build_task_conditioned_moe_kwargs(cfg))
        state = adapt_init_state_for_multitask_model(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

        preds = []
        bs = 128
        for start in range(0, len(ds), bs):
            end = min(start + bs, len(ds))
            batch = ds.collate([ds[i] for i in range(start, end)])
            s_emb = torch.stack([smiles_map[mids[i]] for i in range(start, end)]).float().to(device)
            t_emb = torch.stack([text_map[mids[i]] for i in range(start, end)]).float().to(device)
            outputs = model(
                smiles_emb=s_emb,
                text_emb=t_emb,
                hta_emb=batch.hta_embeddings.to(device),
                protein_emb=batch.protein_embeddings.to(device),
                task_type_ids=batch.task_type_ids.to(device),
                measurement_type_ids=batch.measurement_type_ids.to(device),
                dataset_ids=batch.dataset_ids.to(device),
                has_text=batch.has_text.to(device),
                has_real_text=batch.has_real_text.to(device),
                has_hta=batch.has_hta.to(device),
                has_real_hta=batch.has_real_hta.to(device),
                has_structure=batch.has_structure.to(device),
                target_values=batch.target_values.to(device),
                target_mask=batch.target_mask.to(device),
                sample_weights=batch.sample_weights.to(device),
                structure_embeddings=None if batch.structure_embeddings is None else batch.structure_embeddings.to(device),
                structure_scores=batch.structure_scores.to(device),
                kge_scores=batch.kge_scores.to(device),
                kge_mask=batch.kge_mask.to(device),
                graph_pair_features=None if batch.graph_pair_features is None else batch.graph_pair_features.to(device),
                graph_pair_mask=None if batch.graph_pair_mask is None else batch.graph_pair_mask.to(device),
            )
            preds.append(outputs.binary_logits.detach().reshape(-1).cpu().numpy())
        ens += np.concatenate(preds) / len(SEEDS)
        del model, state, ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return ens


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float().unsqueeze(0), b.float().unsqueeze(0)).item())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Tier 2-C device:", device, flush=True)

    het_mols = pd.read_parquet(ROOT / "data/processed/hetionet/molecules.parquet")
    het_smi = dict(zip(het_mols["molecule_id"].astype(str), het_mols["smiles"].astype(str)))

    stored_smiles = parse_embedding_store_payload(torch.load(ROOT / "outputs/precomputed_public_v16b/smiles.pt", map_location="cpu", weights_only=False))[0]
    stored_text = parse_embedding_store_payload(torch.load(ROOT / "outputs/precomputed_public_v16b/text.pt", map_location="cpu", weights_only=False))[0]

    ad_scores = pd.read_csv(ROOT / "outputs/reports/defdti_checkpoint_20261103/ad_panel/ad_panel_scores.csv")
    ad_manifest = pd.read_parquet(ROOT / "outputs/reports/manuscript_provenance_recovery_v1/ad_case/ad_panel_candidate_manifest.parquet")
    drug_folds = ad_scores.dropna(subset=["fold"]).groupby("molecule_id")["fold"].first().to_dict()
    drug_names = ad_manifest.groupby("molecule_id")["drug"].first().to_dict()

    ad_mids = [m for m in sorted(drug_folds.keys()) if m in het_smi and "DB01356" not in m]
    print("AD organic drugs in Hetionet:", [(m, drug_names.get(m), int(drug_folds[m])) for m in ad_mids], flush=True)

    test0 = pd.read_parquet(ROOT / "data/processed/hetionet/splits/drug_coldstart/test_fold_0.parquet")
    test0_mids = sorted(set(test0["molecule_id"].astype(str).unique()) & set(het_smi.keys()))
    ionizable_mids = []
    for m in test0_mids:
        neu = canonical_neutral(het_smi[m])
        prot, q = protonate_ph74(neu)
        if q != 0 and prot != neu:
            ionizable_mids.append(m)
    ionizable_mids = ionizable_mids[:100]
    print(f"Hetionet fold0 ionizable test compounds selected: {len(ionizable_mids)} / {len(test0_mids)}", flush=True)

    all_mids = sorted(set(ad_mids) | set(ionizable_mids))
    variants = {}
    for m in all_mids:
        raw = het_smi[m]
        neu = canonical_neutral(raw)
        tau = canonical_tautomer(neu)
        pro, q = protonate_ph74(neu)
        variants[m] = {
            "raw": raw, "neutral": neu, "tautomer": tau, "ph74": pro,
            "ph74_charge": q,
            "tautomer_changed": tau != neu,
            "ph74_changed": pro != neu,
        }

    uniq_smis = sorted(set(v[k] for v in variants.values() for k in ("raw", "neutral", "tautomer", "ph74")))
    print(f"Encoding {len(uniq_smis)} unique SMILES strings offline...", flush=True)

    molformer = HFSequenceEncoder(EncoderConfig(
        str(ROOT / "third_party/hf_models/ibm-research__MoLFormer-XL-both-10pct"),
        max_length=256, local_files_only=True, trust_remote_code=True
    ))
    mf_embs = molformer.encode(uniq_smis, device=device, batch_size=32)
    mf_by_smi = {s: mf_embs[i] for i, s in enumerate(uniq_smis)}
    del molformer; gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()

    molt5 = HFSequenceEncoder(EncoderConfig(
        str(ROOT / "third_party/hf_models/laituan245__molt5-base"),
        max_length=256, local_files_only=True, trust_remote_code=True
    ))
    mt5_embs = molt5.encode([f"SMILES={s}" for s in uniq_smis], device=device, batch_size=32)
    mt5_by_smi = {s: mt5_embs[i] for i, s in enumerate(uniq_smis)}
    del molt5; gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()

    sc_mf = [cos_sim(mf_by_smi[variants[m]["raw"]], stored_smiles[m]) for m in all_mids if m in stored_smiles]
    sc_mt5 = [cos_sim(mt5_by_smi[variants[m]["raw"]], stored_text[m]) for m in all_mids if m in stored_text]
    print(f"Self-consistency vs stored embeddings: MoLFormer min/mean cos = {min(sc_mf):.6f}/{np.mean(sc_mf):.6f}; MolT5 = {min(sc_mt5):.6f}/{np.mean(sc_mt5):.6f}", flush=True)

    emb_maps = {}
    for mode in ("neutral", "tautomer", "ph74"):
        emb_maps[mode] = (
            {m: mf_by_smi[variants[m][mode]] for m in all_mids},
            {m: mt5_by_smi[variants[m][mode]] for m in all_mids},
        )

    ad_records = []
    for m in ad_mids:
        fold = int(drug_folds[m])
        sub = ad_manifest[ad_manifest["molecule_id"].astype(str) == m].reset_index(drop=True)
        z_by_mode = {}
        for mode in ("neutral", "tautomer", "ph74"):
            z_by_mode[mode] = score_pairs_with_custom_embeddings(sub, fold, emb_maps[mode][0], emb_maps[mode][1], device)
        for i in range(len(sub)):
            ad_records.append({
                "molecule_id": m,
                "drug": str(sub.iloc[i]["drug"]),
                "target": str(sub.iloc[i]["target_symbol"]),
                "fold": fold,
                "ph74_charge": variants[m]["ph74_charge"],
                "tautomer_changed": variants[m]["tautomer_changed"],
                "ph74_changed": variants[m]["ph74_changed"],
                "z_neutral": float(z_by_mode["neutral"][i]),
                "z_tautomer": float(z_by_mode["tautomer"][i]),
                "z_ph74": float(z_by_mode["ph74"][i]),
                "p_neutral": float(expit(z_by_mode["neutral"][i])),
                "p_tautomer": float(expit(z_by_mode["tautomer"][i])),
                "p_ph74": float(expit(z_by_mode["ph74"][i])),
            })
    df_ad = pd.DataFrame(ad_records)
    ad_ion = df_ad[df_ad["ph74_changed"]]

    def summarize_pair_shift(df_sub, col_ref, col_alt, z_ref, z_alt):
        return {
            "n_pairs": int(len(df_sub)),
            "spearman_rho": round(float(spearmanr(df_sub[z_ref], df_sub[z_alt])[0]), 4),
            "pearson_r": round(float(pearsonr(df_sub[z_ref], df_sub[z_alt])[0]), 4),
            "mean_abs_delta_p": round(float(np.mean(np.abs(df_sub[col_alt] - df_sub[col_ref]))), 4),
            "median_abs_delta_p": round(float(np.median(np.abs(df_sub[col_alt] - df_sub[col_ref]))), 4),
            "mean_abs_delta_z": round(float(np.mean(np.abs(df_sub[z_alt] - df_sub[z_ref]))), 4),
        }

    ad_per_drug = []
    for m in ad_mids:
        sub = df_ad[df_ad["molecule_id"] == m]
        ad_per_drug.append({
            "molecule_id": m,
            "drug": drug_names.get(m, m),
            "ph74_charge": variants[m]["ph74_charge"],
            "ph74_changed": variants[m]["ph74_changed"],
            "tautomer_changed": variants[m]["tautomer_changed"],
            "mf_cos_neutral_vs_ph74": round(cos_sim(mf_by_smi[variants[m]["neutral"]], mf_by_smi[variants[m]["ph74"]]), 4),
            "mt5_cos_neutral_vs_ph74": round(cos_sim(mt5_by_smi[variants[m]["neutral"]], mt5_by_smi[variants[m]["ph74"]]), 4),
            "mean_abs_delta_p_ph74": round(float(np.mean(np.abs(sub["p_ph74"] - sub["p_neutral"]))), 4),
            "spearman_z_ph74": round(float(spearmanr(sub["z_neutral"], sub["z_ph74"])[0]), 4),
        })

    t0_sub = test0[test0["molecule_id"].astype(str).isin(set(ionizable_mids))].reset_index(drop=True)
    for col, default in [("has_text", 1.0), ("has_real_text", 1.0), ("has_hta", 0.0), ("has_real_hta", 0.0),
                         ("has_structure", 0.0), ("target_mask", 1.0), ("sample_weight", 1.0),
                         ("source_dataset", "hetionet"), ("dataset_name", "hetionet"),
                         ("task_type", "binary_cls"), ("measurement_type", "binary")]:
        if col not in t0_sub.columns:
            t0_sub[col] = default
    z_t0 = {}
    for mode in ("neutral", "tautomer", "ph74"):
        z_t0[mode] = score_pairs_with_custom_embeddings(t0_sub, 0, emb_maps[mode][0], emb_maps[mode][1], device)
    y0 = t0_sub["label"].to_numpy(dtype=int)

    het_ion_df = pd.DataFrame({
        "y": y0,
        "z_neutral": z_t0["neutral"], "z_tautomer": z_t0["tautomer"], "z_ph74": z_t0["ph74"],
        "p_neutral": expit(z_t0["neutral"]), "p_tautomer": expit(z_t0["tautomer"]), "p_ph74": expit(z_t0["ph74"]),
    })
    het_summary = {
        "n_ionizable_compounds": len(ionizable_mids),
        "n_tautomer_changed_compounds": int(sum(variants[m]["tautomer_changed"] for m in ionizable_mids)),
        "charge_counts": {str(k): int(v) for k, v in pd.Series([variants[m]["ph74_charge"] for m in ionizable_mids]).value_counts().to_dict().items()},
        "n_test_pairs": int(len(y0)),
        "n_positives": int(y0.sum()),
        "auprc_neutral": round(float(average_precision_score(y0, z_t0["neutral"])), 4),
        "auprc_tautomer": round(float(average_precision_score(y0, z_t0["tautomer"])), 4),
        "auprc_ph74": round(float(average_precision_score(y0, z_t0["ph74"])), 4),
        "auroc_neutral": round(float(roc_auc_score(y0, z_t0["neutral"])), 4),
        "auroc_tautomer": round(float(roc_auc_score(y0, z_t0["tautomer"])), 4),
        "auroc_ph74": round(float(roc_auc_score(y0, z_t0["ph74"])), 4),
        "mf_cos_neutral_vs_ph74_mean": round(float(np.mean([cos_sim(mf_by_smi[variants[m]["neutral"]], mf_by_smi[variants[m]["ph74"]]) for m in ionizable_mids])), 4),
        "mt5_cos_neutral_vs_ph74_mean": round(float(np.mean([cos_sim(mt5_by_smi[variants[m]["neutral"]], mt5_by_smi[variants[m]["ph74"]]) for m in ionizable_mids])), 4),
        "shift_neutral_vs_tautomer": summarize_pair_shift(het_ion_df, "p_neutral", "p_tautomer", "z_neutral", "z_tautomer"),
        "shift_neutral_vs_ph74": summarize_pair_shift(het_ion_df, "p_neutral", "p_ph74", "z_neutral", "z_ph74"),
    }

    out = {
        "device": str(device),
        "self_consistency": {
            "molformer_cos_min": round(float(min(sc_mf)), 6),
            "molformer_cos_mean": round(float(np.mean(sc_mf)), 6),
            "molt5_cos_min": round(float(min(sc_mt5)), 6),
            "molt5_cos_mean": round(float(np.mean(sc_mt5)), 6),
        },
        "ad_panel_organic": {
            "n_drugs": len(ad_mids),
            "n_ionizable_drugs": int(sum(variants[m]["ph74_changed"] for m in ad_mids)),
            "all_organic_shift_tautomer": summarize_pair_shift(df_ad, "p_neutral", "p_tautomer", "z_neutral", "z_tautomer"),
            "all_organic_shift_ph74": summarize_pair_shift(df_ad, "p_neutral", "p_ph74", "z_neutral", "z_ph74"),
            "ionizable_only_shift_ph74": summarize_pair_shift(ad_ion, "p_neutral", "p_ph74", "z_neutral", "z_ph74"),
            "per_drug": ad_per_drug,
        },
        "hetionet_fold0_ionizable_test": het_summary,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
