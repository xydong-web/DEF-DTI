#!/usr/bin/env python3
"""E2 expansion aggregator (2026-11-06; VALIDATION only): fold-level and cell-level contrasts of the seven-feature EH2-G mechanism study.

Reads outputs/reports/defdti_e2_expansion/{ablation,permutation}/*; for every (dataset, regime, fold):
  AUPRC of the eight ablation arms (VALID entity-grouped OOF), mean over the null seeds of the two placebo arms (TRAIN labels permuted before the vote features are built);
  contrasts  full7 - z_only | full7 - degree2 | votes_plus_degree5 - degree2 | degree2 - z_only | votes3 - z_only | full7 - full7_placebo | votes_plus_degree5 - votes_degree_placebo5
Cell level: mean over the confirmation folds (fold >= 1) with a 95% t interval over folds, the number of positive folds; fold 0 (development fold) reported separately.
Also: reproducibility check of the new tree against the 2026-11-05 results (same seeds 3001 / 3002 must give the same placebo values).
"""
from __future__ import annotations

import glob
import json
import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(os.environ.get("DEFDTI_WORK_ROOT", str(Path(__file__).resolve().parents[2])))
E2 = Path(os.environ.get("DEFDTI_E2_DIR", str(ROOT / "outputs/reports/defdti_e2_expansion")))
OLD = Path(os.environ.get("DEFDTI_E2_BASELINE_DIR", str(ROOT / "outputs/reports/defdti_e2_baseline")))
OUT = E2 / "analysis"
CONTRASTS = {
    "full7_minus_z": ("full7", "z_only"),
    "full7_minus_degree2": ("full7", "degree2"),
    "votes_plus_degree5_minus_degree2": ("votes_plus_degree5", "degree2"),
    "degree2_minus_z": ("degree2", "z_only"),
    "votes3_minus_z": ("votes3", "z_only"),
    "maxsim2_minus_z": ("maxsim2", "z_only"),
}


def tint(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ab = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(E2 / "ablation/*/feature_ablation_valid_oof.csv")))], ignore_index=True)
    pm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(E2 / "permutation/*/train_label_perm_vs_true_valid_oof.csv")))], ignore_index=True)
    ab = ab.drop_duplicates(["dataset", "regime", "fold", "arm"])
    wide = ab.pivot_table(index=["dataset", "regime", "fold"], columns="arm", values="valid_cv_ap").reset_index()
    seeds = pm.groupby(["dataset", "regime", "fold"]).train_label_perm_seed.nunique().rename("n_null_seeds")
    placebo = pm.groupby(["dataset", "regime", "fold"]).agg(ap_full7_placebo=("ap_full7_vote_placebo", "mean"), ap_votes_degree_placebo5=("ap_votes_degree_placebo5", "mean"),
                                                            sd_full7_placebo=("ap_full7_vote_placebo", "std"), ap_votes_degree_true5=("ap_votes_degree_true5", "mean")).reset_index()
    fold = wide.merge(placebo, on=["dataset", "regime", "fold"], how="outer").merge(seeds.reset_index(), on=["dataset", "regime", "fold"], how="left")
    for name, (a, b) in CONTRASTS.items():
        fold[name] = fold[a] - fold[b]
    fold["full7_minus_placebo"] = fold["full7"] - fold["ap_full7_placebo"]
    fold["votes_plus_degree5_minus_placebo"] = fold["votes_plus_degree5"] - fold["ap_votes_degree_placebo5"]
    fold.to_csv(OUT / "e2_fold_table.csv", index=False)
    cols = list(CONTRASTS) + ["full7_minus_placebo", "votes_plus_degree5_minus_placebo"]
    rows = []
    for (ds, reg), g in fold.groupby(["dataset", "regime"]):
        conf = g[g.fold >= 1]
        r = dict(dataset=ds, regime=reg, n_conf_folds=int(len(conf)), n_null_seeds_min=int(g.n_null_seeds.min()) if g.n_null_seeds.notna().any() else 0,
                 ap_z_only=float(conf.z_only.mean()), ap_degree2=float(conf.degree2.mean()), ap_votes_plus_degree5=float(conf.votes_plus_degree5.mean()), ap_full7=float(conf.full7.mean()))
        for c in cols:
            m, lo, hi = tint(conf[c])
            r[c], r[c + "_lo"], r[c + "_hi"], r[c + "_folds_pos"] = m, lo, hi, int((conf[c] > 0).sum())
            d0 = g[g.fold == 0][c]
            r[c + "_dev_fold0"] = float(d0.iloc[0]) if len(d0) else float("nan")
        rows.append(r)
    cell = pd.DataFrame(rows)
    cell.to_csv(OUT / "e2_cell_summary.csv", index=False)
    summ = {"n_cells": int(len(cell)), "n_fold_rows": int(len(fold)), "script": "reproducibility/scripts/defdti_20261106_e2_aggregate.py", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for c in cols:
        summ[f"cells_with_interval_above_zero__{c}"] = int((cell[c + "_lo"] > 0).sum())
        summ[f"cells_with_interval_below_zero__{c}"] = int((cell[c + "_hi"] < 0).sum())
        summ[f"cells_mean_positive__{c}"] = int((cell[c] > 0).sum())
    # reproducibility against the 2026-11-05 tree (protein-cold Activation / Inhibition, seeds 3001, 3002)
    old = [pd.read_csv(f) for f in glob.glob(str(OLD / "eh2g_true_train_label_permutation/*/train_label_perm_vs_true_valid_oof.csv"))]
    if old:
        old = pd.concat(old)
        k = ["dataset", "regime", "fold", "train_label_perm_seed"]
        m = old.merge(pm, on=k, suffixes=("_old", "_new"))
        if len(m):
            summ["reproducibility_vs_20261105"] = {"n_matched_records": int(len(m)), "max_abs_diff_ap_full7_vote_placebo": float((m.ap_full7_vote_placebo_old - m.ap_full7_vote_placebo_new).abs().max()),
                                                  "max_abs_diff_ap_full7": float((m.ap_full7_old - m.ap_full7_new).abs().max())}
    (OUT / "e2_summary.json").write_text(json.dumps(summ, indent=1))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(json.dumps(summ, indent=1))
    show = ["dataset", "regime", "n_conf_folds", "n_null_seeds_min", "ap_z_only", "ap_degree2", "ap_full7", "full7_minus_z", "full7_minus_degree2", "full7_minus_degree2_lo", "full7_minus_degree2_hi",
            "full7_minus_placebo", "full7_minus_placebo_lo", "full7_minus_placebo_hi", "votes_plus_degree5_minus_degree2"]
    print(cell[show].round(4).to_string())


if __name__ == "__main__":
    main()
