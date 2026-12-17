#!/usr/bin/env python3
"""Tier 1 extras:
1. Figure 7 PDB-vs-UniProt numbering audit & canonical pocket residue ranks.
2. Hetionet Stage 3 fitted (w, b) & 99th-pct residual magnitudes across 10 folds.
3. Hetionet 10-fold warm-start split-half validation check (base+residual vs temp).
4. Activation compound-disjoint Tanimoto floor sensitivity (tau=0.0 vs 0.2 vs 0.3).
"""
from __future__ import annotations
import json, sys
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
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from smhdti.encoders.precomputed import parse_embedding_store_payload

OUT = Path(os.environ.get("DEFDTI_AUDIT_OUT", str(REPO_ROOT / "audit_results"))) / "tier1_extras.json"


def ece_score(y, p, n_bins=15):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def fit_temperature(y, z):
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    def nll(log_t):
        t = np.exp(log_t)
        p = np.clip(expit(z / t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = minimize_scalar(nll, bounds=(-2.0, 2.0), method="bounded")
    return float(np.exp(res.x))


def audit_figure7_canonical_residues():
    f7 = ROOT / "outputs/reports/residue_attribution/figure7_current_model_20261114"
    df = pd.read_csv(f7 / "residue_contact_attribution.csv")
    df_ig = df[df["method"] == "integrated_gradients"].copy()
    canonical = {
        "ACHE": {
            "catalytic_triad": [203, 334, 447],
            "CAS_aromatic": [86, 133, 337, 338],
            "PAS": [72, 124, 286, 341],
            "oxyanion_acyl": [121, 122, 204, 295, 297],
        },
        "JAK2": {
            "hinge": [930, 931, 932],
            "catalytic_and_gatekeeper": [882, 929],
            "DFG_motif": [994, 995, 996],
            "G_loop_and_floor": [855, 863, 983],
        },
        "PPARG": {
            "LBD_H12_contacts": [285, 288, 289, 323, 326, 364, 449, 473],
        },
    }
    cases_out = {}
    for cid, grp in df_ig.groupby("case_id"):
        grp = grp.sort_values("attribution_score", ascending=False).reset_index(drop=True)
        grp["attribution_rank"] = np.arange(1, len(grp) + 1, dtype=int)
        target = str(grp["target_name"].iloc[0])
        drug = str(grp["drug_name"].iloc[0])
        pdb = str(grp["pdb_id"].iloc[0])
        offsets = (grp["ordinal"] - grp["resseq"]).value_counts().to_dict()
        offsets = {int(k): int(v) for k, v in offsets.items()}
        n_scored = int(len(grp))
        top10 = grp.head(10)[["resseq", "ordinal", "resname", "min_ligand_distance", "attribution_score", "attribution_rank"]].to_dict(orient="records")
        can_res = {}
        for role, resseqs in canonical.get(target, {}).items():
            rows = []
            for r in resseqs:
                sub = grp[grp["resseq"] == r]
                if len(sub):
                    row = sub.iloc[0]
                    rows.append({
                        "resseq": int(row["resseq"]),
                        "ordinal": int(row["ordinal"]),
                        "resname": str(row["resname"]),
                        "rank": int(row["attribution_rank"]),
                        "n_scored": n_scored,
                        "pct_rank": round(100.0 * int(row["attribution_rank"]) / n_scored, 2),
                        "score": round(float(row["attribution_score"]), 6),
                        "min_dist_A": round(float(row["min_ligand_distance"]), 3),
                    })
                else:
                    rows.append({"resseq": int(r), "missing_in_pdb_or_truncated": True})
            can_res[role] = rows
        cases_out[cid] = {
            "drug": drug, "target": target, "pdb_id": pdb,
            "n_scored": n_scored,
            "ordinal_minus_resseq_counts": offsets,
            "top10": top10,
            "canonical_residues": can_res,
        }
    return cases_out


def audit_hetionet_stage3_and_split_valid():
    cold_dir = Path(os.environ.get("DEFDTI_HET_COLD_DIR", str(ROOT / "outputs/reports/defdti_archive/stage5_kgview/final_final1")))
    cold_folds = []
    for f in range(10):
        tj = cold_dir / f"task_drug_coldstart_fold{f}.json"
        if tj.exists():
            d = json.loads(tj.read_text())
            sp = pd.read_parquet(cold_dir / f"scores_drug_coldstart_fold{f}.parquet")
            b_std = float(sp["B"].std())
            r_diff = (sp["additive"] - sp["B"]).to_numpy()
            cold_folds.append({
                "fold": f,
                "w_additive": float(d["w_additive"]),
                "c_additive": float(d["c_additive"]),
                "absr_p99_additive": float(d["absr_p99_additive"]),
                "absr_max_additive": float(d["absr_max_additive"]),
                "base_logit_std": b_std,
                "residual_std": float(np.std(r_diff)),
                "residual_to_base_std_ratio": float(np.std(r_diff) / max(b_std, 1e-8)),
                "ap_B": float(d["ap_B"]),
                "ap_additive": float(d["ap_additive"]),
                "ap_bounded": float(d["ap_bounded"]),
            })
    df_cf = pd.DataFrame(cold_folds)
    cold_summary = {
        "n_folds": len(cold_folds),
        "w_additive_mean": float(df_cf["w_additive"].mean()),
        "w_additive_sd": float(df_cf["w_additive"].std(ddof=1)),
        "w_additive_min": float(df_cf["w_additive"].min()),
        "w_additive_max": float(df_cf["w_additive"].max()),
        "c_additive_mean": float(df_cf["c_additive"].mean()),
        "c_additive_min": float(df_cf["c_additive"].min()),
        "c_additive_max": float(df_cf["c_additive"].max()),
        "absr_p99_mean": float(df_cf["absr_p99_additive"].mean()),
        "absr_max_mean": float(df_cf["absr_max_additive"].mean()),
        "base_logit_std_mean": float(df_cf["base_logit_std"].mean()),
        "residual_std_mean": float(df_cf["residual_std"].mean()),
        "residual_to_base_std_ratio_mean": float(df_cf["residual_to_base_std_ratio"].mean()),
        "folds": cold_folds,
    }

    warm_dir = Path(os.environ.get("DEFDTI_HET_WARM_DIR", str(ROOT / "outputs/reports/defdti_archive/x10/scores")))
    warm_rows = []
    rng = np.random.default_rng(20261215)
    for f in range(10):
        df = pd.read_parquet(warm_dir / f"hetionet__warm_start__fold{f}.parquet")
        val = df[df["split"] == "valid"].reset_index(drop=True)
        tst = df[df["split"] == "test"].reset_index(drop=True)
        yv = val["label"].to_numpy(dtype=int)
        yt = tst["label"].to_numpy(dtype=int)

        def build_X(frame):
            z_p = frame["z_ens"].to_numpy(dtype=float)
            r_base = frame["R"].to_numpy(dtype=float)
            kge_d = (frame["additive"] - frame["R"]).to_numpy(dtype=float)
            cov = frame["kg_cov"].to_numpy(dtype=float)
            return np.column_stack([z_p, r_base, kge_d, cov])

        Xv = build_X(val)
        Xt = build_X(tst)
        lr_full = LogisticRegression(C=0.5, max_iter=500).fit(Xv, yv)
        zv_full = lr_full.decision_function(Xv)
        zt_full = lr_full.decision_function(Xt)
        t_full = fit_temperature(yv, zv_full)
        pt_full = expit(zt_full / t_full)

        t_saved_full = fit_temperature(yv, val["FINAL"].to_numpy(dtype=float))
        pt_saved_full = expit(tst["FINAL"].to_numpy(dtype=float) / t_saved_full)

        pos_idx = np.where(yv == 1)[0]
        neg_idx = np.where(yv == 0)[0]
        rng.shuffle(pos_idx); rng.shuffle(neg_idx)
        idx_a = np.concatenate([pos_idx[:len(pos_idx)//2], neg_idx[:len(neg_idx)//2]])
        idx_b = np.concatenate([pos_idx[len(pos_idx)//2:], neg_idx[len(neg_idx)//2:]])

        lr_half = LogisticRegression(C=0.5, max_iter=500).fit(Xv[idx_a], yv[idx_a])
        zv_b = lr_half.decision_function(Xv[idx_b])
        zt_half = lr_half.decision_function(Xt)
        t_half = fit_temperature(yv[idx_b], zv_b)
        pt_half = expit(zt_half / t_half)

        t_saved_half = fit_temperature(yv[idx_b], val["FINAL"].to_numpy(dtype=float)[idx_b])
        pt_saved_half = expit(tst["FINAL"].to_numpy(dtype=float) / t_saved_half)

        warm_rows.append({
            "fold": f,
            "saved_full_auprc": float(average_precision_score(yt, pt_saved_full)),
            "saved_full_brier": float(brier_score_loss(yt, pt_saved_full)),
            "saved_full_ece": ece_score(yt, pt_saved_full),
            "saved_half_brier": float(brier_score_loss(yt, pt_saved_half)),
            "saved_half_ece": ece_score(yt, pt_saved_half),
            "refit_full_auprc": float(average_precision_score(yt, pt_full)),
            "refit_half_auprc": float(average_precision_score(yt, pt_half)),
            "refit_full_auroc": float(roc_auc_score(yt, pt_full)),
            "refit_half_auroc": float(roc_auc_score(yt, pt_half)),
            "refit_full_brier": float(brier_score_loss(yt, pt_full)),
            "refit_half_brier": float(brier_score_loss(yt, pt_half)),
            "refit_full_ece": ece_score(yt, pt_full),
            "refit_half_ece": ece_score(yt, pt_half),
            "T_full": t_full,
            "T_half": t_half,
        })
    df_w = pd.DataFrame(warm_rows)
    warm_summary = {
        "n_folds": len(warm_rows),
        "refit_full_auprc_mean": float(df_w["refit_full_auprc"].mean()),
        "refit_half_auprc_mean": float(df_w["refit_half_auprc"].mean()),
        "delta_auprc_mean": float((df_w["refit_half_auprc"] - df_w["refit_full_auprc"]).mean()),
        "refit_full_brier_mean": float(df_w["refit_full_brier"].mean()),
        "refit_half_brier_mean": float(df_w["refit_half_brier"].mean()),
        "refit_full_ece_mean": float(df_w["refit_full_ece"].mean()),
        "refit_half_ece_mean": float(df_w["refit_half_ece"].mean()),
        "saved_full_brier_mean": float(df_w["saved_full_brier"].mean()),
        "saved_half_brier_mean": float(df_w["saved_half_brier"].mean()),
        "saved_full_ece_mean": float(df_w["saved_full_ece"].mean()),
        "saved_half_ece_mean": float(df_w["saved_half_ece"].mean()),
        "folds": warm_rows,
    }
    return {"drug_coldstart_stage3_params": cold_summary, "warm_start_split_valid": warm_summary}


def audit_tanimoto_floor_activation():
    prot_store = parse_embedding_store_payload(torch.load(ROOT / "outputs/precomputed_public_v16b/protein.pt", map_location="cpu", weights_only=False))[0]
    mols = pd.read_parquet(ROOT / "data/processed/activation/molecules.parquet")
    smi_col = next(c for c in mols.columns if "smiles" in c.lower())
    smi_map = dict(zip(mols["molecule_id"].astype(str), mols[smi_col].astype(str)))

    all_mids = sorted(smi_map.keys())
    fps = {}
    for mid, smi in smi_map.items():
        m = Chem.MolFromSmiles(smi)
        fps[mid] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None

    def tanimoto_matrix(q_mids, r_mids):
        mat = np.zeros((len(q_mids), len(r_mids)), dtype=np.float32)
        r_fps = [fps.get(m) for m in r_mids]
        for i, qm in enumerate(q_mids):
            qf = fps.get(qm)
            if qf is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(qf, [f if f is not None else qf for f in r_fps])
            for j, rf in enumerate(r_fps):
                if rf is not None:
                    mat[i, j] = sims[j]
        return mat

    def prot_cos_matrix(q_pids, r_pids):
        def get_mat(pids):
            arr = []
            for p in pids:
                v = prot_store[p].float().numpy()
                arr.append(v / max(np.linalg.norm(v), 1e-8))
            return np.vstack(arr).astype(np.float32)
        return np.clip(get_mat(q_pids) @ get_mat(r_pids).T, 0.0, 1.0)

    def build_features(df_q, train_df, S_cc_full, S_pp_full, m_idx, p_idx, tau=0.0, self_exclude_entity=False):
        tr_mids = sorted(train_df["molecule_id"].astype(str).unique())
        tr_pids = sorted(train_df["protein_id"].astype(str).unique())
        tm2i = {m: i for i, m in enumerate(tr_mids)}
        tp2i = {p: i for i, p in enumerate(tr_pids)}
        A = np.zeros((len(tr_mids), len(tr_pids)), dtype=np.float32)
        pos_tr = train_df[train_df["label"] == 1]
        for m, p in zip(pos_tr["molecule_id"].astype(str), pos_tr["protein_id"].astype(str)):
            A[tm2i[m], tp2i[p]] = 1.0
        deg_c = A.sum(axis=1)
        deg_p = A.sum(axis=0)

        q_mids = df_q["molecule_id"].astype(str).tolist()
        q_pids = df_q["protein_id"].astype(str).tolist()
        uniq_qm = sorted(set(q_mids))
        uniq_qp = sorted(set(q_pids))
        qm2i = {m: i for i, m in enumerate(uniq_qm)}
        qp2i = {p: i for i, p in enumerate(uniq_qp)}

        Wc_raw = S_cc_full[np.ix_([m_idx[m] for m in uniq_qm], [m_idx[m] for m in tr_mids])].copy()
        Wp_raw = S_pp_full[np.ix_([p_idx[p] for p in uniq_qp], [p_idx[p] for p in tr_pids])].copy()
        if self_exclude_entity:
            for i, m in enumerate(uniq_qm):
                if m in tm2i:
                    Wc_raw[i, tm2i[m]] = -1.0
            for j, p in enumerate(uniq_qp):
                if p in tp2i:
                    Wp_raw[j, tp2i[p]] = -1.0

        maxsim_c = np.clip(Wc_raw.max(axis=1), 0.0, 1.0)
        maxsim_p = np.clip(Wp_raw.max(axis=1), 0.0, 1.0)

        def topk_mask(S, k=30, floor=0.0):
            W = np.zeros_like(S)
            kk = min(k, S.shape[1])
            idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            rows = np.arange(S.shape[0])[:, None]
            vals = np.maximum(S[rows, idx], 0.0)
            if floor > 0.0:
                vals = np.where(vals >= floor, vals, 0.0)
            W[rows, idx] = vals
            return W

        Wc = topk_mask(Wc_raw, k=30, floor=tau)
        Wp = topk_mask(Wp_raw, k=30, floor=0.0)
        Wp_all = topk_mask(S_pp_full[np.ix_([p_idx[p] for p in uniq_qp], [p_idx[p] for p in tr_pids])].copy(), k=30, floor=0.0)

        wc_sum = np.maximum(Wc.sum(axis=1, keepdims=True), 1e-8)
        wp_sum = np.maximum(Wp.sum(axis=1, keepdims=True), 1e-8)
        wp_all_sum = np.maximum(Wp_all.sum(axis=1, keepdims=True), 1e-8)

        C1_mat = (Wc @ A) / wc_sum
        C2_mat = (Wp @ A.T) / wp_sum
        C3_mat = (Wc @ A @ Wp_all.T) / (wc_sum @ wp_all_sum.T)

        feats = np.zeros((len(df_q), 7), dtype=np.float32)
        for row_i, (m, p) in enumerate(zip(q_mids, q_pids)):
            mi = qm2i[m]; pi = qp2i[p]
            c1 = C1_mat[mi, tp2i[p]] if p in tp2i else 0.0
            c2 = C2_mat[pi, tm2i[m]] if m in tm2i else 0.0
            c3 = C3_mat[mi, pi]
            dc = deg_c[tm2i[m]] if m in tm2i else 0.0
            dp = deg_p[tp2i[p]] if p in tp2i else 0.0
            feats[row_i] = [
                np.log1p(20.0 * c1), np.log1p(20.0 * c2), np.log1p(20.0 * c3),
                np.log1p(dc), np.log1p(dp), maxsim_c[mi], maxsim_p[pi]
            ]
        return feats

    all_pids = sorted(pd.read_parquet(ROOT / "data/processed/activation/proteins.parquet")["protein_id"].astype(str).unique())
    m_idx = {m: i for i, m in enumerate(all_mids)}
    p_idx = {p: i for i, p in enumerate(all_pids)}
    S_cc = tanimoto_matrix(all_mids, all_mids)
    S_pp = prot_cos_matrix(all_pids, all_pids)

    results = {}
    for tau in (0.0, 0.2, 0.3):
        fold_metrics = []
        for f in range(5):
            sp_dir = ROOT / "data/processed/activation/splits/drug_coldstart"
            tr = pd.read_parquet(sp_dir / f"train_fold_{f}.parquet")
            va = pd.read_parquet(sp_dir / f"valid_fold_{f}.parquet")
            te = pd.read_parquet(sp_dir / f"test_fold_{f}.parquet")
            sc = pd.read_parquet(Path(os.environ.get("DEFDTI_SCORES_DIR", str(REPO_ROOT / "results/scores"))) / f"activation__drug_coldstart__fold{f}.parquet")
            sc_va = sc[sc["split"] == "valid"].merge(va[["molecule_id", "protein_id", "label"]], on=["molecule_id", "protein_id", "label"])
            sc_te = sc[sc["split"] == "test"].merge(te[["molecule_id", "protein_id", "label"]], on=["molecule_id", "protein_id", "label"])
            z_col = "z_ens" if "z_ens" in sc.columns else ("z_pair" if "z_pair" in sc.columns else "Z")

            tr_mids = np.array(sorted(tr["molecule_id"].astype(str).unique()))
            rng = np.random.default_rng(100 + f)
            perm = rng.permutation(len(tr_mids))
            groups = np.array_split(tr_mids[perm], 10)
            X_tr_oof = np.zeros((len(tr), 7), dtype=np.float32)
            for g_mids in groups:
                g_set = set(g_mids.tolist())
                mask = tr["molecule_id"].astype(str).isin(g_set).to_numpy()
                X_tr_oof[mask] = build_features(tr[mask], tr[~mask], S_cc, S_pp, m_idx, p_idx, tau=tau, self_exclude_entity=False)

            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, random_state=42)
            clf.fit(X_tr_oof, tr["label"].to_numpy(dtype=int))

            X_va = build_features(sc_va, tr, S_cc, S_pp, m_idx, p_idx, tau=tau, self_exclude_entity=True)
            X_te = build_features(sc_te, tr, S_cc, S_pp, m_idx, p_idx, tau=tau, self_exclude_entity=True)
            p_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1 - 1e-6)
            p_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
            eta_va = np.log(p_va / (1 - p_va))
            eta_te = np.log(p_te / (1 - p_te))

            z_va = sc_va[z_col].to_numpy(dtype=float)
            z_te = sc_te[z_col].to_numpy(dtype=float)
            y_va = sc_va["label"].to_numpy(dtype=int)
            y_te = sc_te["label"].to_numpy(dtype=int)

            comb = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([z_va, eta_va]), y_va)
            s_te = comb.decision_function(np.column_stack([z_te, eta_te]))

            low_mask = X_te[:, 5] < 0.5
            fold_metrics.append({
                "fold": f,
                "pair_only_all": float(average_precision_score(y_te, z_te)),
                "comb_all": float(average_precision_score(y_te, s_te)),
                "eta_only_all": float(average_precision_score(y_te, eta_te)),
                "n_low_sim": int(low_mask.sum()),
                "pair_only_low_sim": float(average_precision_score(y_te[low_mask], z_te[low_mask])) if low_mask.any() and y_te[low_mask].sum() > 0 else None,
                "comb_low_sim": float(average_precision_score(y_te[low_mask], s_te[low_mask])) if low_mask.any() and y_te[low_mask].sum() > 0 else None,
            })
        dff = pd.DataFrame(fold_metrics)
        results[f"tau_{tau:.1f}"] = {
            "comb_all_mean": float(dff["comb_all"].mean()),
            "pair_only_all_mean": float(dff["pair_only_all"].mean()),
            "comb_low_sim_mean": float(dff["comb_low_sim"].dropna().mean()),
            "pair_only_low_sim_mean": float(dff["pair_only_low_sim"].dropna().mean()),
            "eta_only_all_mean": float(dff["eta_only_all"].mean()),
            "folds": fold_metrics,
        }
    return results


def main():
    out = {}
    print("[1/3] Auditing Figure 7 numbering & canonical pocket residues...", flush=True)
    out["figure7_canonical_residues"] = audit_figure7_canonical_residues()
    print("[2/3] Auditing Hetionet Stage 3 params & split-validation...", flush=True)
    out["hetionet_stage3_and_split_valid"] = audit_hetionet_stage3_and_split_valid()
    print("[3/3] Auditing Tanimoto floor sensitivity on Activation compound-cold...", flush=True)
    out["tanimoto_floor_activation_drug_cold"] = audit_tanimoto_floor_activation()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
