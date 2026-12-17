#!/usr/bin/env python3
"""Tier 2-A (Major 1): Inference-only Stage 1 head decomposition (f_main vs f_pair).
Uses forward hooks directly on TaskConditionedMoEPairModel.forward() so z_main + z_pair
matches outputs.binary_logits within < 1e-4 on every batch. Zero retraining.
"""
from __future__ import annotations
import gc, hashlib, json, sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DEFDTI_WORK_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
sys.modules.setdefault("numexpr", None)
sys.modules.setdefault("bottleneck", None)

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from smhdti.data.datasets import PrecomputedMultimodalDataset
from smhdti.cli.model_kwargs import build_task_conditioned_moe_kwargs
from smhdti.cli.predict_multitask import adapt_init_state_for_multitask_model
from smhdti.models.task_conditioned_moe import TaskConditionedMoEPairModel
from smhdti.utils import load_yaml

OUT = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results"))) / "tier2_a_head_decomp.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def forward_with_hooks(model: TaskConditionedMoEPairModel, batch, device: torch.device):
    cap = {}
    h1 = model.binary_shared_paper_head.register_forward_hook(
        lambda m, inp, out: cap.__setitem__("z_main", out.detach().reshape(-1))
    )
    h2 = model.paper_binary_hierarchical_logit_head.register_forward_hook(
        lambda m, inp, out: cap.__setitem__("z_pair", out.detach().reshape(-1))
    )
    try:
        outputs = model(
            smiles_emb=batch.smiles_embeddings.to(device),
            text_emb=batch.text_embeddings.to(device),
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
    finally:
        h1.remove()
        h2.remove()
    zm = cap["z_main"]
    zp = cap["z_pair"]
    zt = outputs.binary_logits.detach().reshape(-1)
    max_err = float(((zm + zp) - zt).abs().max().item())
    return zm.cpu().numpy(), zp.cpu().numpy(), zt.cpu().numpy(), max_err


def eval_regime(label: str, rev_tag: str, name_prefix: str, seeds=(42, 43, 44), device=None):
    seed_rows = []
    ens_main = ens_pair = ens_total = y_ref = None
    for seed in seeds:
        name = f"{name_prefix}_trainseed{seed}"
        cfgp = ROOT / f"configs/generated/{rev_tag}/{name}.yaml"
        ckpt = ROOT / f"outputs/reports/{rev_tag}/models/{name}/multitask_best.pt"
        cfg = load_yaml(cfgp)
        df = pd.read_parquet(ROOT / cfg["test_manifests"][0])
        ds = PrecomputedMultimodalDataset(
            manifest_path=None,
            frame=df,
            smiles_store=ROOT / cfg["smiles_store"],
            text_store=ROOT / cfg["text_store"],
            protein_store=ROOT / cfg["protein_store"],
            hta_store=None,
        )
        model = TaskConditionedMoEPairModel(**build_task_conditioned_moe_kwargs(cfg))
        state = adapt_init_state_for_multitask_model(torch.load(ckpt, map_location="cpu", weights_only=False))
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

        zm_list, zp_list, zt_list = [], [], []
        max_err = 0.0
        bs = 256
        for start in range(0, len(ds), bs):
            batch = ds.collate([ds[i] for i in range(start, min(start + bs, len(ds)))])
            zm, zp, zt, err = forward_with_hooks(model, batch, device)
            zm_list.append(zm); zp_list.append(zp); zt_list.append(zt)
            max_err = max(max_err, err)
        assert max_err < 1e-4, f"Decomposition mismatch on {name}: {max_err}"

        zm = np.concatenate(zm_list)
        zp = np.concatenate(zp_list)
        zt = np.concatenate(zt_list)
        y = df["label"].to_numpy(dtype=int)
        if y_ref is None:
            y_ref = y
            ens_main = np.zeros_like(zm, dtype=np.float64)
            ens_pair = np.zeros_like(zp, dtype=np.float64)
            ens_total = np.zeros_like(zt, dtype=np.float64)
        ens_main += zm / len(seeds)
        ens_pair += zp / len(seeds)
        ens_total += zt / len(seeds)

        v_m = float(np.var(zm))
        v_p = float(np.var(zp))
        seed_rows.append({
            "seed": seed,
            "checkpoint": str(ckpt.relative_to(ROOT)),
            "checkpoint_sha256": sha256_file(ckpt)[:16],
            "n_test": int(len(y)),
            "n_pos": int(y.sum()),
            "max_recon_err": max_err,
            "auprc_main": float(average_precision_score(y, zm)),
            "auprc_pair": float(average_precision_score(y, zp)),
            "auprc_total": float(average_precision_score(y, zt)),
            "auroc_main": float(roc_auc_score(y, zm)),
            "auroc_pair": float(roc_auc_score(y, zp)),
            "auroc_total": float(roc_auc_score(y, zt)),
            "std_main": float(np.std(zm)),
            "std_pair": float(np.std(zp)),
            "std_total": float(np.std(zt)),
            "var_share_main": float(v_m / max(v_m + v_p, 1e-12)),
            "var_share_pair": float(v_p / max(v_m + v_p, 1e-12)),
            "mean_abs_main": float(np.mean(np.abs(zm))),
            "mean_abs_pair": float(np.mean(np.abs(zp))),
            "pearson_r": float(pearsonr(zm, zp)[0]),
            "spearman_rho": float(spearmanr(zm, zp)[0]),
        })
        print(f"[Tier2A] {label} seed={seed} main_ap={seed_rows[-1]['auprc_main']:.4f} pair_ap={seed_rows[-1]['auprc_pair']:.4f} total_ap={seed_rows[-1]['auprc_total']:.4f} var_share={seed_rows[-1]['var_share_main']:.3f}/{seed_rows[-1]['var_share_pair']:.3f} err={max_err:.2e}", flush=True)
        del model, state, ds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    vm_e = float(np.var(ens_main))
    vp_e = float(np.var(ens_pair))
    return {
        "regime": label,
        "n_test": int(len(y_ref)),
        "n_pos": int(y_ref.sum()),
        "ensemble": {
            "auprc_main": float(average_precision_score(y_ref, ens_main)),
            "auprc_pair": float(average_precision_score(y_ref, ens_pair)),
            "auprc_total": float(average_precision_score(y_ref, ens_total)),
            "auroc_main": float(roc_auc_score(y_ref, ens_main)),
            "auroc_pair": float(roc_auc_score(y_ref, ens_pair)),
            "auroc_total": float(roc_auc_score(y_ref, ens_total)),
            "std_main": float(np.std(ens_main)),
            "std_pair": float(np.std(ens_pair)),
            "std_total": float(np.std(ens_total)),
            "var_share_main": float(vm_e / max(vm_e + vp_e, 1e-12)),
            "var_share_pair": float(vp_e / max(vm_e + vp_e, 1e-12)),
            "mean_abs_main": float(np.mean(np.abs(ens_main))),
            "mean_abs_pair": float(np.mean(np.abs(ens_pair))),
            "pearson_r": float(pearsonr(ens_main, ens_pair)[0]),
            "spearman_rho": float(spearmanr(ens_main, ens_pair)[0]),
        },
        "seeds": seed_rows,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Tier 2-A device:", device, flush=True)
    regimes = [
        ("Hetionet_warm_fold0", "defdti_checkpoint_20261102", "hetionet_warm_start_fold0_pair_only"),
        ("Hetionet_compound_disjoint_fold0", "defdti_checkpoint_20261101", "hetionet_drug_coldstart_fold0_pair_only"),
        ("Activation_compound_disjoint_fold0", "defdti_checkpoint_20261102", "activation_drug_coldstart_fold0_pair_only"),
        ("Inhibition_target_disjoint_fold0", "defdti_checkpoint_20261102", "inhibition_protein_coldstart_fold0_pair_only"),
    ]
    out = {"device": str(device), "regimes": []}
    for label, rev, pref in regimes:
        out["regimes"].append(eval_regime(label, rev, pref, device=device))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
