#!/usr/bin/env python3
"""Revision assets (2026-11-06): SCR-DTI rows of Tables 1-7, supplementary tables and the numbers used in the text, from the registered score dumps and analyses.

Reads only existing result files (no model, no TEST fitting). Writes outputs/reports/scrdti_revision_20261106/assets/{rows,si,numbers.json}.
Sources: x11/six (threshold metrics of the EH2-G system, Final = additive), eh2g_final_reaggregated (63 cell-fold metrics), stage5_kgview (Hetionet EH2 +/- KG residual), stage3_test_eval (Hetionet warm start),
e2_expansion/analysis, e5/e5_final/test, fig3a, x3ext, stage5_fusion, rbfusion/analysis (if present), z_valid manifest + replay predictions (Stage-1 single seeds).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/nfs/home/fragenmgr/code/SMHDTI/fused_s3_project")
REP = ROOT / "outputs/reports"
R6 = REP / "scrdti_revision_20261106"
OUT = R6 / "assets"
for d in ("rows", "si"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
NUM = {}


def pct(x, sd):
    return f"{100 * x:.2f} ({100 * sd:.2f})"


def write(path, text):
    Path(path).write_text(text)


# ------------------------------------------------------------------ Tables 1-3
thr = pd.read_csv(R6 / "x11/six/threshold_metrics_six.csv")
fin = thr[(thr.criterion == "valid_f1") & (thr.arm == "Final")].set_index("dataset")
zman = json.loads((REP / "scrdti_revision_20261102/z_valid/manifest.json").read_text())
for ds, tab in (("drugbank", "T1"), ("kiba", "T2"), ("davis", "T3")):
    r = fin.loc[ds]
    cells = [pct(r[m], r[m + "_sd"]) for m in ("acc", "recall", "precision", "mcc", "f1", "auroc", "auprc")]
    write(OUT / f"rows/{tab}_scr_ensemble.tex", "SCR-DTI (5-seed ensemble) & " + " & ".join(cells) + " \\\\\n")
    NUM[f"{tab}_ens"] = {m: float(r[m]) for m in ("acc", "recall", "precision", "mcc", "f1", "auroc", "auprc")} | {"auprc_lo": float(r.auprc_lo), "auprc_hi": float(r.auprc_hi), "threshold": float(r.threshold)}
    # Stage-1 single models (the 5 manuscript checkpoints, replayed TEST predictions; threshold p = 0.5)
    rows = []
    for run in [x for x in zman["runs"] if x["dataset"] == ds]:
        p = pd.read_parquet(run["test_replay_prediction"], columns=["target_value", "binary_logits"])
        y, s = (p.target_value.to_numpy() > 0.5).astype(int), p.binary_logits.to_numpy()
        pred = s >= 0.0
        tp, fp, fn, tn = [float(v) for v in (np.sum(pred & (y == 1)), np.sum(pred & (y == 0)), np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0)))]
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        mcc = (tp * tn - fp * fn) / max(np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), 1e-12)
        rows.append(dict(acc=(tp + tn) / len(y), recall=rec, precision=prec, mcc=mcc, f1=2 * prec * rec / max(prec + rec, 1e-12), auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s)))
    one = pd.DataFrame(rows)
    write(OUT / f"rows/{tab}_scr_single.tex", "SCR-DTI Stage 1, single model (mean of 5 seeds) & " + " & ".join(pct(one[m].mean(), one[m].std(ddof=1)) for m in ("acc", "recall", "precision", "mcc", "f1", "auroc", "auprc")) + " \\\\\n")
    NUM[f"{tab}_single"] = {m: [float(one[m].mean()), float(one[m].std(ddof=1))] for m in one.columns} | {"n_seeds": int(len(one))}

# ------------------------------------------------------------------ Tables 4, 6, 7 (EH2-G system; folds incl. the development fold 0)
m63 = pd.read_csv(REP / "scrdti_revision_20261105/eh2g_final_reaggregated/eh2g_63fold_7arm_metrics_and_calibration.csv")
m63 = m63[m63.phase == "test"]
REG = [("warm_start", "warm"), ("drug_coldstart", "comp"), ("protein_coldstart", "targ")]
PUB = {  # strongest published value of each column (from the submitted Tables 4, 6, 7; own splits)
    "yamanishi_08": {"ap": {"warm": 0.904, "comp": 0.440, "targ": 0.849}, "auroc": {"warm": 0.977, "comp": 0.828, "targ": 0.955}},
    "activation": {"ap": {"warm": 0.642, "comp": 0.628, "targ": 0.450}, "auroc": {"warm": 0.914, "comp": 0.913, "targ": 0.834}},
    "inhibition": {"ap": {"warm": 0.845, "comp": 0.830, "targ": 0.464}, "auroc": {"warm": 0.954, "comp": 0.948, "targ": 0.823}},
}
for ds, tab in (("yamanishi_08", "T4"), ("activation", "T6"), ("inhibition", "T7")):
    out = {}
    for arm, label in (("FINAL", "SCR-DTI"), ("Z", "SCR-DTI Stage 1 only")):
        ap, au = [], []
        for reg, k in REG:
            g = m63[(m63.dataset == ds) & (m63.regime == reg) & (m63.arm == arm)].sort_values("fold")
            out[(arm, reg)] = dict(n=int(len(g)), ap=float(g.test_ap.mean()), ap_sd=float(g.test_ap.std(ddof=1)), au=float(g.test_auroc.mean()), au_sd=float(g.test_auroc.std(ddof=1)))
        cells = [f"{out[(arm, r)]['ap']:.3f}" for r, _ in REG] + [f"{out[(arm, r)]['au']:.3f}" for r, _ in REG]
        write(OUT / f"rows/{tab}_{'scr' if arm == 'FINAL' else 'stage1'}.tex", label + " & " + " & ".join(cells) + " \\\\\n")
    NUM[tab] = {f"{a}|{r}": v for (a, r), v in out.items()}
    NUM[tab + "_gain_over_best_published_ap"] = {k: out[("FINAL", r)]["ap"] - PUB[ds]["ap"][k] for r, k in REG}
    NUM[tab + "_gain_over_best_published_auroc"] = {k: out[("FINAL", r)]["au"] - PUB[ds]["auroc"][k] for r, k in REG}

# ------------------------------------------------------------------ Table 5 (Hetionet)
kg = pd.read_csv(REP / "scrdti_revision_20261103/stage5_kgview/final_final1/fold_metrics.csv")
hw = pd.read_csv(REP / "scrdti_revision_20261102/stage3_test_eval/final_het_merged/het_fold_metrics.csv")
t5 = {}
d = kg[kg.regime == "drug_coldstart"].sort_values("fold")
t5["comp"] = dict(label="EH2 + additive KG-view residual", n=len(d), ap=d.ap_additive.mean(), ap_sd=d.ap_additive.std(ddof=1), au=d.auroc_additive.mean(), au_sd=d.auroc_additive.std(ddof=1),
                  ap_eh2=d.ap_B.mean(), au_eh2=d.auroc_B.mean())
d = kg[kg.regime == "protein_coldstart"].sort_values("fold")
t5["targ"] = dict(label="EH2 (no KG-view residual)", n=len(d), ap=d.ap_B.mean(), ap_sd=d.ap_B.std(ddof=1), au=d.auroc_B.mean(), au_sd=d.auroc_B.std(ddof=1),
                  ap_with_kg=d.ap_additive.mean(), au_with_kg=d.auroc_additive.mean())
d = hw[hw.regime == "warm_start"].sort_values("fold")
t5["warm"] = dict(label="pair logit + warm-start evidence + additive KG-view residual", n=len(d), ap=d.ap_FINAL.mean(), ap_sd=d.ap_FINAL.std(ddof=1), au=d.auroc_FINAL.mean(), au_sd=d.auroc_FINAL.std(ddof=1),
                  ap_Z=d.ap_Z.mean(), ap_R=d.ap_R.mean())
for r in ("drug_coldstart", "protein_coldstart"):
    dz = hw[hw.regime == r].sort_values("fold")
    t5["comp" if r == "drug_coldstart" else "targ"].update(ap_Z=float(dz.ap_Z.mean()), au_Z=float(dz.auroc_Z.mean()), ap_stage3_R=float(dz.ap_R.mean()), ap_stage3_final=float(dz.ap_FINAL.mean()))
t5["warm"].update(au_Z=float(d.auroc_Z.mean()))
NUM["T5"] = {k: {kk: (float(vv) if not isinstance(vv, str) else vv) for kk, vv in v.items()} for k, v in t5.items()}
cells = [f"{t5[k]['ap']:.3f}" for k in ("warm", "comp", "targ")] + [f"{t5[k]['au']:.3f}" for k in ("warm", "comp", "targ")]
write(OUT / "rows/T5_scr.tex", "SCR-DTI & " + " & ".join(cells) + " \\\\\n")
PUB5 = {"ap": {"warm": 0.879, "comp": 0.529, "targ": 0.651}, "auroc": {"warm": 0.981, "comp": 0.855, "targ": 0.921}}
NUM["T5_gain_over_best_published_ap"] = {k: t5[k]["ap"] - PUB5["ap"][k] for k in ("warm", "comp", "targ")}
NUM["T5_gain_over_best_published_auroc"] = {k: t5[k]["au"] - PUB5["auroc"][k] for k in ("warm", "comp", "targ")}

# ------------------------------------------------------------------ ladder Z -> R -> Final for every cell (supplementary)
lad = []
for (ds, reg), g in m63.groupby(["dataset", "regime"]):
    row = dict(dataset=ds, regime=reg, folds=int(g[g.arm == "FINAL"].shape[0]))
    for arm in ("Z", "R", "FINAL", "bounded_gated"):
        s = g[g.arm == arm]
        row[f"ap_{arm}"], row[f"ap_{arm}_sd"], row[f"auroc_{arm}"] = float(s.test_ap.mean()), float(s.test_ap.std(ddof=1)) if len(s) > 1 else float("nan"), float(s.test_auroc.mean())
    lad.append(row)
lad = pd.DataFrame(lad)
lad.to_csv(OUT / "si/S_ladder_Z_R_Final.csv", index=False)

# ------------------------------------------------------------------ Hetionet gate / bound (stage 3 Table C) and KG-view-on-EH2 (stage 5)
for reg, g in hw.groupby("regime"):
    NUM.setdefault("stage3_forms", {})[reg] = {f: [float(g[f"ap_{f}"].mean()), float(g[f"auroc_{f}"].mean())] for f in ("Z", "R", "additive", "bounded", "bounded_gated", "gated", "FINALsh")}
NUM["stage5_kgview_drug"] = {"n": 9}

# ------------------------------------------------------------------ E2
e2p = R6 / "e2_expansion/analysis/e2_cell_summary.csv"
if e2p.exists():
    e2 = pd.read_csv(e2p)
    e2.to_csv(OUT / "si/S_E2_cell_summary.csv", index=False)
    NUM["E2"] = json.loads((R6 / "e2_expansion/analysis/e2_summary.json").read_text())

# ------------------------------------------------------------------ Fig 3a
f3 = R6 / "fig3a/fig3a_summary.json"
if f3.exists():
    NUM["fig3a"] = json.loads(f3.read_text())

# ------------------------------------------------------------------ X3 extension and Hetionet fusion controls (compact backbone)
x3 = REP / "scrdti_revision_20261104/x3ext/x3ext_final/x3ext_decision_table.csv"
if x3.exists():
    pd.read_csv(x3).to_csv(OUT / "si/S_X3ext_decision_table.csv", index=False)
    NUM["x3ext"] = json.loads((x3.parent / "x3ext_decision.json").read_text())
s5 = REP / "scrdti_revision_20261103/stage5_fusion/final_final1/arm_summary_confirmation_folds.csv"
if s5.exists():
    pd.read_csv(s5).to_csv(OUT / "si/S_stage5_fusion_arm_summary.csv", index=False)
    NUM["stage5_fusion_decision"] = json.loads((s5.parent / "primary_decision.json").read_text())

# ------------------------------------------------------------------ real-backbone control (if finished)
rb = R6 / "rbfusion/analysis/rbfusion_decision_table.csv"
if rb.exists():
    pd.read_csv(rb).to_csv(OUT / "si/S_rbfusion_decision_table.csv", index=False)
    NUM["rbfusion"] = json.loads((rb.parent / "rbfusion_decision.json").read_text())

# ------------------------------------------------------------------ E5 and X11 copies
for f in ("ALL_strata.csv", "ALL_matched.csv", "ALL_neardup.csv", "SUMMARY_strata_by_cell.csv", "SUMMARY_neardup_by_cell.csv", "SUMMARY_matched_by_cell.csv"):
    p = R6 / "e5/e5_final/test" / f
    if p.exists():
        pd.read_csv(p).to_csv(OUT / f"si/S_E5_{f}", index=False)
for part, files in (("six", ("calibration_summary.csv", "margin_strata_summary.csv", "threshold_metrics_six.csv", "x5b_final_macro_cells.csv", "x5b_final_resample_cells.csv")), ("het", ("calibration_summary.csv", "enrichment_hetionet.csv", "margin_strata_summary.csv", "pr_curves_hetionet.csv"))):
    for f in files:
        p = R6 / "x11" / part / f
        if p.exists():
            pd.read_csv(p).to_csv(OUT / f"si/S_X11_{part}_{f}", index=False)

(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
print(json.dumps({k: (v if not isinstance(v, dict) or len(json.dumps(v)) < 700 else "…") for k, v in NUM.items()}, indent=1, default=float)[:9000])
for tab in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
    for f in sorted((OUT / "rows").glob(f"{tab}_*.tex")):
        print(f.name, f.read_text().strip())
