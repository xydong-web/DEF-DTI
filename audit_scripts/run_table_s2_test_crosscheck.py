#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-retraining held-out TEST-split confirmation cross-check for Table S2 (Panel B).

Reuses the exact frozen Stage 1 pair logits (eh2g_test/pass_B/scores/) and the exact
7-feature label-neighborhood constructor (DEF-DTI EH2-G screen helper) to evaluate
feature-group ablations and 5-seed train-label permutation placebos on the held-out
TEST split of all confirmation folds (Yamanishi 08 folds 1-9; Activation/Inhibition
folds 1-4). Zero neural retraining; read-only access to all upstream artifacts.
"""
from __future__ import annotations

import json
import sys
import time
import os
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
FUSED = Path(os.environ.get("DEFDTI_WORK_ROOT", "."))
sys.path.insert(0, str(FUSED / "scripts"))
_HELPER_MOD = os.environ.get("DEFDTI_EH2G_MODULE", "defdti_eh2g_screen")
g = importlib.import_module(_HELPER_MOD) if (FUSED / "scripts" / f"{_HELPER_MOD}.py").exists() else None

SCORES_DIR = Path(os.environ.get("DEFDTI_SCORES_DIR", str(REPO_ROOT / "results/scores")))
OUT_DIR = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results")))

PERM_SEEDS = (3001, 3002, 3003, 3004, 3005)
ARMS = {
    "full7": (0, 1, 2, 3, 4, 5, 6),
    "degree2": (3, 4),
    "votes3": (0, 1, 2),
    "maxsim2": (5, 6),
}
EXPECTED_S13_Z = {
    ("yamanishi_08", "drug_coldstart"): 0.574,
    ("yamanishi_08", "protein_coldstart"): 0.873,
    ("yamanishi_08", "warm_start"): 0.940,
    ("activation", "drug_coldstart"): 0.743,
    ("activation", "protein_coldstart"): 0.467,
    ("activation", "warm_start"): 0.744,
    ("inhibition", "drug_coldstart"): 0.871,
    ("inhibition", "protein_coldstart"): 0.582,
    ("inhibition", "warm_start"): 0.894,
}


def stack_fit_predict(Xva: np.ndarray, yva: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=3000, random_state=0),
    )
    clf.fit(Xva, yva)
    return clf.decision_function(Xte)


def tint(x) -> tuple[float, float, float]:
    a = np.asarray(x, dtype=float)
    m = float(a.mean())
    h = float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return m, m - h, m + h


def load_z_from_pass_b(ds: str, reg: str, fold: int, va: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pq = SCORES_DIR / f"{ds}__{reg}__fold{fold}.parquet"
    df = pd.read_parquet(pq, columns=["molecule_id", "protein_id", "split", "z_ens", "Z", "R"])
    va_sc = df[df["split"] == "valid"].reset_index(drop=True)
    te_sc = df[df["split"] == "test"].reset_index(drop=True)
    va_m = va[["molecule_id", "protein_id"]].merge(va_sc[["molecule_id", "protein_id", "z_ens"]], on=["molecule_id", "protein_id"], how="left")
    te_m = te[["molecule_id", "protein_id"]].merge(te_sc[["molecule_id", "protein_id", "z_ens"]], on=["molecule_id", "protein_id"], how="left")
    assert len(va_m) == len(va) and va_m["z_ens"].notna().all(), (ds, reg, fold, "valid mismatch")
    assert len(te_m) == len(te) and te_m["z_ens"].notna().all(), (ds, reg, fold, "test mismatch")
    return va_m["z_ens"].to_numpy(dtype=float), te_m["z_ens"].to_numpy(dtype=float)


def main() -> int:
    t0 = time.time()
    w2 = g.get_w2()
    specs = [
        ("yamanishi_08", ["drug_coldstart", "protein_coldstart", "warm_start"], list(range(1, 10))),
        ("activation", ["drug_coldstart", "protein_coldstart", "warm_start"], list(range(1, 5))),
        ("inhibition", ["drug_coldstart", "protein_coldstart", "warm_start"], list(range(1, 5))),
    ]
    fold_rows = []
    for ds, regimes, folds in specs:
        mol, prot = g.load_dataset(ds)
        mi = {k: i for i, k in enumerate(mol.molecule_id)}
        pi = {k: i for i, k in enumerate(prot.protein_id)}
        Kd, Kp, _ = w2.kernels(mol, prot)
        for reg in regimes:
            for fold in folds:
                tr, va, te = (g.load_split(ds, reg, fold, st) for st in ("train", "valid", "test"))
                ytr = tr.label.to_numpy(dtype=int)
                yva = va.label.to_numpy(dtype=int)
                yte = te.label.to_numpy(dtype=int)
                zva, zte = load_z_from_pass_b(ds, reg, fold, va, te)

                Xtr = g.train_features(w2, Kd, Kp, mi, pi, tr, reg)
                Xva = g.features(w2, Kd, Kp, mi, pi, tr, va)
                Xte = g.features(w2, Kd, Kp, mi, pi, tr, te)
                assert Xtr.shape == (len(tr), 7) and Xva.shape == (len(va), 7) and Xte.shape == (len(te), 7)

                ap_z = float(average_precision_score(yte, stack_fit_predict(zva[:, None], yva, zte[:, None])))
                row = {"dataset": ds, "regime": reg, "fold": fold, "ap_z": ap_z}
                for arm, cols in ARMS.items():
                    hgb = HistGradientBoostingClassifier(**g.HGB).fit(Xtr[:, cols], ytr)
                    hva = hgb.decision_function(Xva[:, cols])
                    hte = hgb.decision_function(Xte[:, cols])
                    pred = stack_fit_predict(np.column_stack((zva, hva)), yva, np.column_stack((zte, hte)))
                    row[f"ap_{arm}"] = float(average_precision_score(yte, pred))

                placebo_aps = []
                for seed in PERM_SEEDS:
                    perm = tr.copy()
                    rng = np.random.default_rng(seed)
                    perm["label"] = rng.permutation(ytr)
                    trw = g.train_features(w2, Kd, Kp, mi, pi, perm, reg)
                    vaw = g.features(w2, Kd, Kp, mi, pi, perm, va)
                    tew = g.features(w2, Kd, Kp, mi, pi, perm, te)
                    trp, vap, tep = Xtr.copy(), Xva.copy(), Xte.copy()
                    trp[:, :3], vap[:, :3], tep[:, :3] = trw[:, :3], vaw[:, :3], tew[:, :3]
                    hgb = HistGradientBoostingClassifier(**g.HGB).fit(trp, ytr)
                    hva = hgb.decision_function(vap)
                    hte = hgb.decision_function(tep)
                    pred = stack_fit_predict(np.column_stack((zva, hva)), yva, np.column_stack((zte, hte)))
                    placebo_aps.append(float(average_precision_score(yte, pred)))
                row["ap_full7_placebo"] = float(np.mean(placebo_aps))
                fold_rows.append(row)
                print(
                    f"[TEST-S2] {ds:12s} {reg:17s} f{fold} | Z={ap_z:.4f} full={row['ap_full7']:.4f} "
                    f"deg={row['ap_degree2']:.4f} vot={row['ap_votes3']:.4f} msim={row['ap_maxsim2']:.4f} "
                    f"plac={row['ap_full7_placebo']:.4f}",
                    flush=True,
                )

    fdf = pd.DataFrame(fold_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fdf.to_csv(OUT_DIR / "table_s2_test_crosscheck_folds.csv", index=False)

    summary = []
    for ds, regimes, _ in specs:
        for reg in regimes:
            sub = fdf[(fdf["dataset"] == ds) & (fdf["regime"] == reg)]
            z_mean = float(sub["ap_z"].mean())
            exp_z = EXPECTED_S13_Z[(ds, reg)]
            assert abs(z_mean - exp_z) <= 0.0006, f"Z mismatch on {ds} {reg}: got {z_mean:.4f} vs expected {exp_z:.3f}"
            rec = {
                "dataset": ds,
                "regime": reg,
                "n_folds": int(len(sub)),
                "ap_z_test": round(z_mean, 4),
                "expected_s13_z": exp_z,
                "ap_full7_test": round(float(sub["ap_full7"].mean()), 4),
            }
            for cname, col_a, col_b in [
                ("full_minus_z", "ap_full7", "ap_z"),
                ("deg_minus_z", "ap_degree2", "ap_z"),
                ("votes_minus_z", "ap_votes3", "ap_z"),
                ("maxsim_minus_z", "ap_maxsim2", "ap_z"),
                ("full_minus_placebo", "ap_full7", "ap_full7_placebo"),
            ]:
                m, lo, hi = tint((sub[col_a] - sub[col_b]) * 100.0)
                rec[cname] = {"mean": round(m, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
            summary.append(rec)

    payload = {
        "schema": "DEFDTI_TABLE_S2_PANEL_B_TEST_CROSSCHECK_V1",
        "elapsed_sec": round(time.time() - t0, 1),
        "perm_seeds": list(PERM_SEEDS),
        "summary": summary,
    }
    out_json = OUT_DIR / "table_s2_test_crosscheck.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== TABLE S2 PANEL B SUMMARY (TEST SPLIT, CONFIRMATION FOLDS) ===")
    for r in summary:
        def fmt(d):
            return f"{d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"
        print(
            f"  {r['dataset']:12s} {r['regime']:17s} ({r['n_folds']}) | Z={r['ap_z_test']:.3f} (S13={r['expected_s13_z']:.3f}) | "
            f"Full-Z={fmt(r['full_minus_z'])} | Deg-Z={fmt(r['deg_minus_z'])} | "
            f"Vot-Z={fmt(r['votes_minus_z'])} | Max-Z={fmt(r['maxsim_minus_z'])} | Full-Plac={fmt(r['full_minus_placebo'])}"
        )
    print(f"TABLE_S2_TEST_CROSSCHECK_PASSED (elapsed={payload['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
