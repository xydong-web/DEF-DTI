from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DEFDTI_WORK_ROOT", "."))
OUT = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results"))) / "tier1_results.json"
score_dir = Path(os.environ.get("DEFDTI_SCORES_DIR", str(REPO_ROOT / "results/scores")))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def canon_series(series: pd.Series) -> pd.Series:
    uniq = {}
    for s in series.unique():
        m = Chem.MolFromSmiles(str(s))
        uniq[s] = Chem.MolToSmiles(m, canonical=True) if m is not None else str(s)
    return series.map(uniq)


def main() -> None:
    results = {}

    # === TIER 1-A: Protein > 1,022-residue truncation audit (7 benchmarks + perf) ===
    len_rows = []
    for name, p_path, pair_path in [
        ("Yamanishi 08", ROOT / "data/processed/yamanishi_08/proteins.parquet", ROOT / "data/processed/yamanishi_08/all_pairs.parquet"),
        ("Hetionet", ROOT / "data/processed/hetionet/proteins.parquet", ROOT / "data/processed/hetionet/all_pairs.parquet"),
        ("Activation", ROOT / "data/processed/activation/proteins.parquet", ROOT / "data/processed/activation/all_pairs.parquet"),
        ("Inhibition", ROOT / "data/processed/inhibition/proteins.parquet", ROOT / "data/processed/inhibition/all_pairs.parquet"),
        ("Davis", ROOT / "data/processed/davis/proteins.parquet", ROOT / "data/processed/davis/all_pairs.parquet"),
        ("KIBA", ROOT / "data/processed/kiba/proteins.parquet", ROOT / "data/processed/kiba/all_pairs.parquet"),
    ]:
        pdf = pd.read_parquet(p_path)
        lens = pdf["protein_sequence"].astype(str).str.strip().str.len()
        adf = pd.read_parquet(pair_path, columns=["protein_id"])
        gt_ids = set(pdf.loc[lens > 1022, "protein_id"])
        len_rows.append({
            "benchmark": name, "n_proteins": int(len(pdf)), "n_gt1022": int((lens > 1022).sum()),
            "pct_proteins_gt1022": round(float((lens > 1022).mean() * 100), 2),
            "pct_pairs_gt1022": round(float(adf["protein_id"].isin(gt_ids).mean() * 100), 2),
            "median_len": int(lens.median()), "max_len": int(lens.max()),
        })

    db_all = pd.concat([
        pd.read_parquet(ROOT / f"data/processed_evidti/drugbank_official/splits/official_random_8_1_1_seed1/{sp}_fold_0.parquet", columns=["protein_id", "protein_sequence"])
        for sp in ("train", "valid", "test")
    ], ignore_index=True)
    db_u = db_all.drop_duplicates("protein_id")
    db_l = db_u["protein_sequence"].astype(str).str.strip().str.len()
    db_gt = set(db_u.loc[db_l > 1022, "protein_id"])
    len_rows.append({
        "benchmark": "DrugBank", "n_proteins": int(len(db_u)), "n_gt1022": int((db_l > 1022).sum()),
        "pct_proteins_gt1022": round(float((db_l > 1022).mean() * 100), 2),
        "pct_pairs_gt1022": round(float(db_all["protein_id"].isin(db_gt).mean() * 100), 2),
        "median_len": int(db_l.median()), "max_len": int(db_l.max()),
    })

    kiba_split_candidates = sorted(glob.glob(str(ROOT / "data/processed_evidti/kiba_official/splits/*/test_fold_0.parquet")))
    kiba_split_file = Path(kiba_split_candidates[0])
    trunc_perf = []
    for bname, sc_file, sp_file in [
        ("DrugBank", score_dir / "drugbank__official__fold0.parquet", ROOT / "data/processed_evidti/drugbank_official/splits/official_random_8_1_1_seed1/test_fold_0.parquet"),
        ("Davis", score_dir / "davis__official__fold0.parquet", ROOT / "data/processed_evidti/davis_official/splits/official_random_8_1_1_seed3/test_fold_0.parquet"),
        ("KIBA", score_dir / "kiba__official__fold0.parquet", kiba_split_file),
    ]:
        sdf = pd.read_parquet(sc_file)
        tdf = pd.read_parquet(sp_file, columns=["molecule_id", "protein_id", "protein_sequence"])
        m = sdf[sdf["split"] == "test"].merge(tdf, on=["molecule_id", "protein_id"], how="inner")
        m["is_trunc"] = m["protein_sequence"].astype(str).str.strip().str.len() > 1022
        st, sf = m[m["is_trunc"]], m[~m["is_trunc"]]
        trunc_perf.append({
            "benchmark": bname,
            "n_trunc": int(len(st)),
            "auprc_trunc": round(float(average_precision_score(st["label"], st["additive"])), 4),
            "auroc_trunc": round(float(roc_auc_score(st["label"], st["additive"])), 4),
            "n_full": int(len(sf)),
            "auprc_full": round(float(average_precision_score(sf["label"], sf["additive"])), 4),
            "auroc_full": round(float(roc_auc_score(sf["label"], sf["additive"])), 4),
        })
    results["tier1_a_protein_truncation"] = {"length_table": len_rows, "test_perf_comparison": trunc_perf}

    # === TIER 1-B: Matched-denominator potency stratification & strict continuous-gap activity cliffs ===
    potency_res = {}

    # Davis (official active threshold Kd < 10 uM / pKd > 5.0; all tiers restricted to continuous-affinity matched pairs)
    davis_aff = pd.read_parquet(ROOT / "data/processed/davis/affinity_pairs.parquet", columns=["smiles", "protein_sequence", "affinity"])
    davis_aff["csmiles"] = canon_series(davis_aff["smiles"])
    davis_aff["pseq"] = davis_aff["protein_sequence"].astype(str).str.strip()
    davis_aff = davis_aff.groupby(["csmiles", "pseq"], as_index=False)["affinity"].max()
    davis_sc = pd.read_parquet(score_dir / "davis__official__fold0.parquet")
    davis_sp = pd.read_parquet(ROOT / "data/processed_evidti/davis_official/splits/official_random_8_1_1_seed3/test_fold_0.parquet", columns=["molecule_id", "protein_id", "smiles", "protein_sequence"])
    davis_sp["csmiles"] = canon_series(davis_sp["smiles"])
    davis_sp["pseq"] = davis_sp["protein_sequence"].astype(str).str.strip()
    dm = davis_sc[davis_sc["split"] == "test"].merge(davis_sp, on=["molecule_id", "protein_id"]).merge(davis_aff, on=["csmiles", "pseq"], how="left")
    dm["kd_nm"] = 10.0 ** (9.0 - dm["affinity"])
    dm["prob"] = sigmoid(dm["additive"])

    dm_m = dm[dm["affinity"].notna()].copy()
    dm_u = dm[dm["affinity"].isna()]
    d_act = dm_m[dm_m["label"] == 1]
    d_pot = d_act[d_act["kd_nm"] < 100.0]
    d_mod = d_act[(d_act["kd_nm"] >= 100.0) & (d_act["kd_nm"] <= 1000.0)]
    d_wk = d_act[(d_act["kd_nm"] > 1000.0) & (d_act["kd_nm"] < 10000.0)]
    d_in = dm_m[dm_m["label"] == 0]
    assert len(d_pot) + len(d_mod) + len(d_wk) + len(d_in) == len(dm_m), "Davis matched partition mismatch"

    u_d_pm = mannwhitneyu(d_pot["additive"], d_mod["additive"], alternative="two-sided")
    u_d_mw = mannwhitneyu(d_mod["additive"], d_wk["additive"], alternative="two-sided")
    u_d_pw = mannwhitneyu(d_pot["additive"], d_wk["additive"], alternative="two-sided")
    sp_d = spearmanr(d_act["affinity"], d_act["additive"])

    dfps = {}
    for mid, sm in dm_m[["molecule_id", "csmiles"]].drop_duplicates().values:
        mol = Chem.MolFromSmiles(str(sm))
        if mol is not None:
            dfps[mid] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    d_cliffs = {}
    for thr in (0.5, 0.7):
        ct = cf = cp = 0
        ct10 = cf10 = cp10 = 0
        for _, g in dm_m.groupby("protein_id"):
            pr_df, nr_df = g[g["label"] == 1], g[g["label"] == 0]
            for _, pr in pr_df.iterrows():
                f1 = dfps.get(pr["molecule_id"])
                if f1 is None:
                    continue
                for _, nr in nr_df.iterrows():
                    f2 = dfps.get(nr["molecule_id"])
                    if f2 is not None and DataStructs.TanimotoSimilarity(f1, f2) >= thr:
                        ct += 1
                        cf += int(pr["additive"] > nr["additive"])
                        cp += int(pr["Z"] > nr["Z"])
                        if (nr["kd_nm"] / max(pr["kd_nm"], 1e-9)) >= 10.0:
                            ct10 += 1
                            cf10 += int(pr["additive"] > nr["additive"])
                            cp10 += int(pr["Z"] > nr["Z"])
        d_cliffs[f"tan_{thr}"] = {
            "n": ct, "final_correct": cf, "pair_correct": cp,
            "final_acc": round(cf / ct, 4) if ct else None,
            "pair_acc": round(cp / ct, 4) if ct else None,
            "kd_ratio_ge10": {
                "n": ct10, "final_correct": cf10, "pair_correct": cp10,
                "final_acc": round(cf10 / ct10, 4) if ct10 else None,
                "pair_acc": round(cp10 / ct10, 4) if ct10 else None,
            },
        }

    potency_res["davis"] = {
        "matched": f"{len(dm_m)}/{len(dm)}",
        "unmatched": {"n_total": int(len(dm_u)), "n_pos": int((dm_u["label"] == 1).sum()), "n_neg": int((dm_u["label"] == 0).sum())},
        "potent_lt100nM": {"n": int(len(d_pot)), "median_prob": round(float(d_pot["prob"].median()), 4), "mean_prob": round(float(d_pot["prob"].mean()), 4)},
        "moderate_100_1000nM": {"n": int(len(d_mod)), "median_prob": round(float(d_mod["prob"].median()), 4), "mean_prob": round(float(d_mod["prob"].mean()), 4)},
        "weak_1000_10000nM": {"n": int(len(d_wk)), "median_prob": round(float(d_wk["prob"].median()), 4), "mean_prob": round(float(d_wk["prob"].mean()), 4)},
        "inactive": {"n": int(len(d_in)), "median_prob": round(float(d_in["prob"].median()), 4), "mean_prob": round(float(d_in["prob"].mean()), 4)},
        "mwu_test": "two-sided",
        "mwu_p": float(u_d_pm.pvalue),
        "mwu_mod_vs_weak_p": float(u_d_mw.pvalue),
        "mwu_pot_vs_weak_p": float(u_d_pw.pvalue),
        "spearman_actives_rho": round(float(sp_d.statistic), 4),
        "spearman_p": float(sp_d.pvalue),
        "cliffs": d_cliffs,
    }

    # KIBA (official active threshold KIBA >= 12.1; all tiers restricted to continuous-affinity matched pairs)
    kiba_aff = pd.read_parquet(ROOT / "data/processed/kiba/affinity_pairs.parquet", columns=["smiles", "protein_sequence", "affinity"])
    kiba_aff["csmiles"] = canon_series(kiba_aff["smiles"])
    kiba_aff["pseq"] = kiba_aff["protein_sequence"].astype(str).str.strip()
    kiba_aff = kiba_aff.groupby(["csmiles", "pseq"], as_index=False)["affinity"].max()
    kiba_sc = pd.read_parquet(score_dir / "kiba__official__fold0.parquet")
    kiba_sp = pd.read_parquet(kiba_split_file, columns=["molecule_id", "protein_id", "smiles", "protein_sequence"])
    kiba_sp["csmiles"] = canon_series(kiba_sp["smiles"])
    kiba_sp["pseq"] = kiba_sp["protein_sequence"].astype(str).str.strip()
    km = kiba_sc[kiba_sc["split"] == "test"].merge(kiba_sp, on=["molecule_id", "protein_id"]).merge(kiba_aff, on=["csmiles", "pseq"], how="left")
    km["prob"] = sigmoid(km["additive"])

    km_m = km[km["affinity"].notna()].copy()
    km_u = km[km["affinity"].isna()]
    k_act = km_m[km_m["label"] == 1]
    k_hi = k_act[k_act["affinity"] >= 13.0]
    k_mo = k_act[(k_act["affinity"] >= 12.1) & (k_act["affinity"] < 13.0)]
    k_in = km_m[km_m["label"] == 0]
    assert len(k_hi) + len(k_mo) + len(k_in) == len(km_m), "KIBA matched partition mismatch"

    u_k = mannwhitneyu(k_hi["additive"], k_mo["additive"], alternative="two-sided")
    sp_k = spearmanr(k_act["affinity"], k_act["additive"])

    kfps = {}
    for mid, sm in km_m[["molecule_id", "csmiles"]].drop_duplicates().values:
        mol = Chem.MolFromSmiles(str(sm))
        if mol is not None:
            kfps[mid] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    gap_thresholds = (0.0, 0.5, 1.0, 1.5, 2.0)
    k_cliff_stats = {g: [0, 0, 0] for g in gap_thresholds}  # [n, final_ok, pair_ok]
    for _, g in km_m.groupby("protein_id"):
        pr_df, nr_df = g[g["label"] == 1], g[g["label"] == 0]
        if len(pr_df) == 0 or len(nr_df) == 0:
            continue
        p_mids = pr_df["molecule_id"].tolist()
        n_mids = nr_df["molecule_id"].tolist()
        p_add, p_z, p_aff = pr_df["additive"].to_numpy(), pr_df["Z"].to_numpy(), pr_df["affinity"].to_numpy()
        n_add, n_z, n_aff = nr_df["additive"].to_numpy(), nr_df["Z"].to_numpy(), nr_df["affinity"].to_numpy()
        v_idx = [i for i, m in enumerate(n_mids) if m in kfps]
        v_fps = [kfps[n_mids[i]] for i in v_idx]
        if not v_fps:
            continue
        for pi, pm in enumerate(p_mids):
            fp1 = kfps.get(pm)
            if fp1 is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fp1, v_fps)
            for idx_pos, sim in enumerate(sims):
                if sim >= 0.7:
                    ni = v_idx[idx_pos]
                    gap = float(p_aff[pi] - n_aff[ni])
                    f_ok = int(p_add[pi] > n_add[ni])
                    p_ok = int(p_z[pi] > n_z[ni])
                    for gthr in gap_thresholds:
                        if gap >= gthr:
                            st_arr = k_cliff_stats[gthr]
                            st_arr[0] += 1
                            st_arr[1] += f_ok
                            st_arr[2] += p_ok

    def fmt_cliff(arr):
        n, cf, cp = arr
        return {
            "n": n, "final_correct": cf, "pair_correct": cp,
            "final_acc": round(cf / n, 4) if n else None,
            "pair_acc": round(cp / n, 4) if n else None,
        }

    potency_res["kiba"] = {
        "matched": f"{len(km_m)}/{len(km)}",
        "unmatched": {"n_total": int(len(km_u)), "n_pos": int((km_u["label"] == 1).sum()), "n_neg": int((km_u["label"] == 0).sum())},
        "high_ge13": {"n": int(len(k_hi)), "median_prob": round(float(k_hi["prob"].median()), 4), "mean_prob": round(float(k_hi["prob"].mean()), 4)},
        "moderate_12.1_13": {"n": int(len(k_mo)), "median_prob": round(float(k_mo["prob"].median()), 4), "mean_prob": round(float(k_mo["prob"].mean()), 4)},
        "inactive": {"n": int(len(k_in)), "median_prob": round(float(k_in["prob"].median()), 4), "mean_prob": round(float(k_in["prob"].mean()), 4)},
        "mwu_test": "two-sided",
        "mwu_p": float(u_k.pvalue),
        "spearman_actives_rho": round(float(sp_k.statistic), 4),
        "spearman_p": float(sp_k.pvalue),
        "cliffs_tan_0.7": fmt_cliff(k_cliff_stats[0.0]),
        "cliffs_tan_0.7_by_dkiba": {f"dkiba_ge_{g}": fmt_cliff(k_cliff_stats[g]) for g in gap_thresholds},
    }
    results["tier1_b_potency_and_cliffs"] = potency_res

    # === TIER 1-C: Validation split-half temperature calibration sensitivity ===
    def fit_temp(logits, y):
        def nll(log_t):
            t = np.exp(log_t)
            p = np.clip(sigmoid(logits / t), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
        return float(np.exp(res.x))

    def ece_15(y, p):
        bins = np.linspace(0, 1, 16)
        e = 0.0
        for i in range(15):
            m = (p >= bins[i]) & (p < bins[i + 1] if i < 14 else p <= bins[i + 1])
            if m.sum() > 0:
                e += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
        return float(e)

    cal_checks = []
    for fn in ["drugbank__official__fold0.parquet", "davis__official__fold0.parquet", "kiba__official__fold0.parquet", "activation__drug_coldstart__fold0.parquet", "inhibition__drug_coldstart__fold0.parquet"]:
        p = score_dir / fn
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        v = df[df["split"] == "valid"].reset_index(drop=True)
        t = df[df["split"] == "test"].reset_index(drop=True)
        if len(v) < 20 or len(t) < 20:
            continue
        t_full = fit_temp(v["additive"].to_numpy(), v["label"].to_numpy())
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(v))
        v2 = v.iloc[idx[len(v) // 2:]]
        t_half = fit_temp(v2["additive"].to_numpy(), v2["label"].to_numpy())
        p_full = sigmoid(t["additive"].to_numpy() / t_full)
        p_half = sigmoid(t["additive"].to_numpy() / t_half)
        y_t = t["label"].to_numpy()
        cal_checks.append({
            "cell": fn.replace(".parquet", ""),
            "T_full": round(t_full, 4), "T_half": round(t_half, 4),
            "ece_full": round(ece_15(y_t, p_full), 5), "ece_half": round(ece_15(y_t, p_half), 5),
            "brier_full": round(float(brier_score_loss(y_t, p_full)), 5), "brier_half": round(float(brier_score_loss(y_t, p_half)), 5),
        })
    results["tier1_c_split_valid_calibration"] = cal_checks

    # === TIER 1-D: Figure 7 4-pair averages ===
    fig7_dir = ROOT / "outputs/reports/residue_attribution/figure7_current_model_20261114"
    pm = pd.read_csv(fig7_dir / "pair_metrics.csv")
    ens = pd.read_csv(fig7_dir / "ensemble_all_sequence_scores.csv")
    results["tier1_d_figure7"] = {
        "pair_metrics": pm.to_dict(orient="records"),
        "pair_summary": {c: {"mean": round(float(pm[c].mean()), 4), "median": round(float(pm[c].median()), 4)} for c in pm.select_dtypes(include=[np.number]).columns},
        "ens_cols": list(ens.columns),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("DAVIS:", json.dumps(potency_res["davis"]))
    print("KIBA:", json.dumps(potency_res["kiba"]))
    print("TIER1_SAVED:", OUT)


if __name__ == "__main__":
    main()
