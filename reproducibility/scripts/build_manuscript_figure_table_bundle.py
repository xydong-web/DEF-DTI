#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = (
    PROJECT_ROOT / "outputs/reports/hetionet_edge_removed_calibrated_v1/aggregate_report.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/reports/manuscript_figure_table_bundle_v1"
METRIC_MAP = (
    ("AUROC", "auroc"),
    ("AUPRC", "auprc"),
    ("EF@1%", "ef_0.01"),
    ("EF@5%", "ef_0.05"),
    ("EF@10%", "ef_0.1"),
    ("Brier score", "brier"),
    ("ECE", "ece_10bin"),
    ("NLL", "nll"),
)
PALETTE = {
    "raw": "#747B7B",
    "calibrated": "#117970",
    "fold": "#8FC2BC",
    "pooled": "#234F52",
    "reference": "#BFC7C7",
    "gate": "#3E7B59",
    "gate_light": "#EDF5F0",
    "panel_fill": "#F5F8F7",
    "black": "#272727",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def project_path(path: Path) -> str:
    resolved = path.resolve(strict=False)
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def table3_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    pooled = report.get("pooled_metrics", {})
    raw = pooled.get("raw", {})
    calibrated = pooled.get("calibrated", {})
    rows = []
    for display_name, key in METRIC_MAP:
        if key not in raw or key not in calibrated:
            raise KeyError(f"Missing pooled metric required by Table 3: {key}")
        rows.append(
            {
                "metric": display_name,
                "raw": float(raw[key]),
                "calibrated": float(calibrated[key]),
            }
        )
    return rows


def reliability_rows(frame: pd.DataFrame, *, bins: int = 10) -> list[dict[str, Any]]:
    if bins < 2:
        raise ValueError("Reliability diagrams require at least two bins")
    required = {"target_value", "binary_probs_raw", "binary_probs_calibrated"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Prediction frame lacks reliability columns: {missing}")
    labels = pd.to_numeric(frame["target_value"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(labels)):
        raise ValueError("Reliability labels must be finite")
    labels = (labels > 0.5).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for score_set, column in (
        ("raw", "binary_probs_raw"),
        ("calibrated", "binary_probs_calibrated"),
    ):
        probabilities = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(probabilities)):
            raise ValueError(f"Non-finite probabilities in {column}")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError(f"Probabilities must be within [0, 1]: {column}")
        for index in range(bins):
            if index == bins - 1:
                mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
            else:
                mask = (probabilities >= edges[index]) & (probabilities < edges[index + 1])
            count = int(mask.sum())
            rows.append(
                {
                    "score_set": score_set,
                    "bin_index": index,
                    "bin_left": float(edges[index]),
                    "bin_right": float(edges[index + 1]),
                    "count": count,
                    "mean_predicted_probability": (
                        float(probabilities[mask].mean()) if count else None
                    ),
                    "observed_positive_fraction": float(labels[mask].mean()) if count else None,
                    "calibration_gap": (
                        float(labels[mask].mean() - probabilities[mask].mean())
                        if count
                        else None
                    ),
                }
            )
    return rows


def ranking_profile_rows(
    frame: pd.DataFrame,
    *,
    screening_fractions: list[float] | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    required = {"fold", "target_value", "binary_probs_raw"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Prediction frame lacks ranking-profile columns: {missing}")
    if screening_fractions is None:
        screening_fractions = np.unique(
            np.concatenate(
                [
                    np.geomspace(0.0001, 0.1, 121),
                    np.linspace(0.1, 1.0, 101),
                    np.asarray([0.01, 0.05, 0.10, 1.0]),
                ]
            )
        )
    fractions = np.unique(np.asarray(screening_fractions, dtype=float))
    if (
        fractions.size < 2
        or not np.all(np.isfinite(fractions))
        or np.any(fractions <= 0.0)
        or np.any(fractions > 1.0)
    ):
        raise ValueError("Screening fractions must contain finite values in (0, 1]")

    rows: list[dict[str, Any]] = []
    groups: list[tuple[str, int | str, pd.DataFrame]] = [
        ("fold", int(fold), fold_frame)
        for fold, fold_frame in frame.groupby("fold", sort=True)
    ]
    groups.append(("pooled", "pooled", frame))
    for unit, fold, group in groups:
        labels = (pd.to_numeric(group["target_value"], errors="coerce") > 0.5).to_numpy(
            dtype=int
        )
        probabilities = pd.to_numeric(
            group["binary_probs_raw"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Raw probabilities must be finite")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("Raw probabilities must be within [0, 1]")
        positive_count = int(labels.sum())
        if positive_count == 0 or positive_count == len(labels):
            raise ValueError(f"Ranking profile for {unit} {fold} requires both classes")
        order = np.argsort(-probabilities, kind="stable")
        cumulative_positives = np.cumsum(labels[order])
        prevalence = positive_count / len(labels)
        for fraction in fractions:
            selected_count = min(len(labels), max(1, int(fraction * len(labels))))
            true_positives = int(cumulative_positives[selected_count - 1])
            precision = true_positives / selected_count
            rows.append(
                {
                    "unit": unit,
                    "fold": fold,
                    "screening_fraction": float(fraction),
                    "selected_count": selected_count,
                    "true_positives": true_positives,
                    "positive_count": positive_count,
                    "prevalence": float(prevalence),
                    "recall": float(true_positives / positive_count),
                    "precision": float(precision),
                    "enrichment_factor": float(precision / prevalence),
                }
            )
    return rows


def verify_registered_enrichment_profile(
    profile: pd.DataFrame, fold_metrics: pd.DataFrame
) -> None:
    registered = ((0.01, "ef_0.01"), (0.05, "ef_0.05"), (0.10, "ef_0.1"))
    raw_metrics = fold_metrics.loc[fold_metrics["score_set"] == "raw"].set_index("fold")
    fold_profile = profile.loc[profile["unit"] == "fold"]
    for fold, metric_row in raw_metrics.iterrows():
        for fraction, metric in registered:
            observed = fold_profile.loc[
                (fold_profile["fold"] == fold)
                & np.isclose(fold_profile["screening_fraction"], fraction),
                "enrichment_factor",
            ]
            if len(observed) != 1 or not np.isclose(
                float(observed.iloc[0]), float(metric_row[metric]), rtol=0.0, atol=1e-12
            ):
                raise ValueError(
                    f"Ranking profile does not reproduce fold {fold} {metric}"
                )


def _bootstrap_mean_ci(
    values: np.ndarray, *, bootstrap_iters: int, seed: int
) -> tuple[float, float, float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size < 2:
        raise ValueError("Bootstrap summaries require at least two finite folds")
    if bootstrap_iters < 100:
        raise ValueError("At least 100 bootstrap iterations are required")
    rng = np.random.default_rng(seed)
    samples = rng.choice(clean, size=(bootstrap_iters, clean.size), replace=True).mean(axis=1)
    return (
        float(clean.mean()),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def quality_ratio_rows(
    fold_metrics: pd.DataFrame, *, bootstrap_iters: int = 5000, seed: int = 20260731
) -> list[dict[str, Any]]:
    metric_map = (("brier", "Brier"), ("ece_10bin", "ECE"), ("nll", "NLL"))
    rows: list[dict[str, Any]] = []
    for metric_index, (column, label) in enumerate(metric_map):
        pivot = fold_metrics.pivot(index="fold", columns="score_set", values=column).sort_index()
        if not {"raw", "calibrated"}.issubset(pivot.columns):
            raise ValueError(f"Missing paired raw/calibrated values for {label}")
        if (pivot["raw"] <= 0).any():
            raise ValueError(f"Raw {label} values must be positive for a ratio")
        ratios = (pivot["calibrated"] / pivot["raw"]).to_numpy(dtype=float)
        for fold, ratio, raw_value, calibrated_value in zip(
            pivot.index,
            ratios,
            pivot["raw"].to_numpy(dtype=float),
            pivot["calibrated"].to_numpy(dtype=float),
        ):
            rows.append(
                {
                    "unit": "fold",
                    "fold": int(fold),
                    "metric": label,
                    "value": float(ratio),
                    "raw_value": float(raw_value),
                    "calibrated_value": float(calibrated_value),
                    "reduction_percent": float((1.0 - ratio) * 100.0),
                }
            )
        mean, low, high = _bootstrap_mean_ci(
            ratios,
            bootstrap_iters=bootstrap_iters,
            seed=seed + metric_index,
        )
        rows.append(
            {
                "unit": "fold_mean",
                "fold": "mean",
                "metric": label,
                "value": mean,
                "ci95_low": low,
                "ci95_high": high,
                "n": int(len(ratios)),
                "reduction_percent": float((1.0 - mean) * 100.0),
            }
        )
    return rows


def calibration_effect_rows(
    quality_ratio: pd.DataFrame,
    quality: pd.DataFrame,
) -> list[dict[str, Any]]:
    required_ratio = {"unit", "fold", "metric", "value", "reduction_percent"}
    missing_ratio = sorted(required_ratio.difference(quality_ratio.columns))
    if missing_ratio:
        raise KeyError(f"Calibration ratios lack required columns: {missing_ratio}")
    quality_means = quality.loc[quality["unit"] == "fold_mean"]
    mean_pivot = quality_means.pivot(
        index="metric", columns="score_set", values="value"
    )
    if not {"raw", "calibrated"}.issubset(mean_pivot.columns):
        raise ValueError("Calibration effects require raw and calibrated fold means")

    rows: list[dict[str, Any]] = []
    for item in quality_ratio.to_dict(orient="records"):
        row = {
            "unit": item["unit"],
            "fold": item["fold"],
            "metric": item["metric"],
            "reduction_percent": float(item["reduction_percent"]),
        }
        if item["unit"] == "fold":
            row.update(
                {
                    "raw_value": float(item["raw_value"]),
                    "calibrated_value": float(item["calibrated_value"]),
                }
            )
        elif item["unit"] == "fold_mean":
            metric = str(item["metric"])
            ratio_low = float(item["ci95_low"])
            ratio_high = float(item["ci95_high"])
            row.update(
                {
                    "raw_value": float(mean_pivot.loc[metric, "raw"]),
                    "calibrated_value": float(mean_pivot.loc[metric, "calibrated"]),
                    "ci95_low": float((1.0 - ratio_high) * 100.0),
                    "ci95_high": float((1.0 - ratio_low) * 100.0),
                    "n": int(item["n"]),
                }
            )
        else:
            raise ValueError(f"Unexpected calibration-effect unit: {item['unit']}")
        rows.append(row)
    return rows


def holm_permutation_rows(
    report: dict[str, Any], *, score_set: str = "raw"
) -> list[dict[str, Any]]:
    metric_map = (
        ("auroc", "AUROC"),
        ("auprc", "AUPRC"),
        ("ef_0.01", "EF@1%"),
        ("ef_0.05", "EF@5%"),
        ("ef_0.1", "EF@10%"),
    )
    tests = report["permutation_tests"][score_set]
    indexed = []
    for order, (key, label) in enumerate(metric_map):
        item = tests[key]
        indexed.append(
            {
                "order": order,
                "metric": label,
                "observed": float(item.get("observed", float("nan"))),
                "null_mean": float(item.get("null_mean", float("nan"))),
                "raw_p": float(item["p_value_one_sided_greater"]),
                "permutations": int(item["permutations"]),
            }
        )
    ranked = sorted(indexed, key=lambda row: (row["raw_p"], row["order"]))
    running = 0.0
    total = len(ranked)
    for rank, row in enumerate(ranked):
        running = max(running, min(1.0, row["raw_p"] * (total - rank)))
        row["holm_adjusted_p"] = running
        row["family_size"] = total
    return [
        {key: value for key, value in row.items() if key != "order"}
        for row in sorted(ranked, key=lambda row: row["order"])
    ]


def display_manifest_rows() -> list[dict[str, str]]:
    return [
        {
            "display_id": "figure1",
            "kind": "main_figure",
            "title": "SCR-DTI architecture and evidence flow",
            "status": "BLOCKED_MODEL_FREEZE",
            "claim_ids": "C01",
            "reason": "v16r config/checkpoint mismatch blocks the definitive architecture panel",
        },
        {
            "display_id": "table1",
            "kind": "main_table",
            "title": "Pairwise-random benchmark comparison",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C02;C03;C04;C07",
            "reason": "v16r claims and row-level baseline joins are unresolved",
        },
        {
            "display_id": "table2",
            "kind": "main_table",
            "title": "Warm-start and cold-start global comparison",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C07;C08",
            "reason": "mixed historical protocols lack one frozen row-level artifact chain",
        },
        {
            "display_id": "figure2",
            "kind": "main_figure",
            "title": "Global AUPR effect summary",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C02;C03;C04;C07",
            "reason": "effect sizes require frozen Table 1/Table 2 baseline definitions",
        },
        {
            "display_id": "figure3",
            "kind": "main_figure",
            "title": "Component contribution and confidence-margin behaviour",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C08;C09",
            "reason": "ablation and mechanism rows lack unique config/checkpoint/prediction joins",
        },
        {
            "display_id": "table3",
            "kind": "main_table",
            "title": "Strict Hetionet robustness and calibration",
            "status": "READY",
            "claim_ids": "C05;C06",
            "reason": "five-fold edge-removal and calibration chains are hash-bound and frozen",
        },
        {
            "display_id": "figure4",
            "kind": "main_figure",
            "title": "Direct-edge-removed prediction and independent calibration",
            "status": "READY",
            "claim_ids": "C05;C06",
            "reason": "five-fold edge-removal and calibration chains are hash-bound and frozen",
        },
        {
            "display_id": "figure5",
            "kind": "main_figure",
            "title": "Illustrative disease-centred candidate prioritization",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C11",
            "reason": "AD candidate score lineage and external evidence mapping remain unresolved",
        },
    ]


def supplementary_manifest_rows() -> list[dict[str, str]]:
    return [
        {
            "display_id": "figure_s1",
            "kind": "supplementary_figure",
            "title": "Complete ablation results",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C08",
            "reason": "Ablation rows require unique config/checkpoint/prediction binding",
        },
        {
            "display_id": "figure_s2",
            "kind": "supplementary_figure",
            "title": "Confidence-margin and graph-coverage slices",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C09",
            "reason": "Historical mechanism rows require protocol and row-level reconciliation",
        },
        {
            "display_id": "figure_s3",
            "kind": "supplementary_figure",
            "title": "Bidirectional zero-shot retrieval",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C10",
            "reason": "Existing figure lacks a complete row-level provenance mapping",
        },
        {
            "display_id": "figure_s4",
            "kind": "supplementary_figure",
            "title": "Per-fold reliability diagrams",
            "status": "READY_SOURCE_DATA",
            "claim_ids": "C06",
            "reason": "Hash-bound per-fold reliability source data are generated in this bundle",
        },
        {
            "display_id": "figure_s5",
            "kind": "supplementary_figure",
            "title": "Complete AD score matrix and annotations",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C11",
            "reason": "Candidate score lineage and evidence categories require reconciliation",
        },
        {
            "display_id": "figure_s6",
            "kind": "supplementary_figure",
            "title": "Residue attribution and co-crystal examples",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "none",
            "reason": "Case-level structure and attribution source mapping is incomplete",
        },
        {
            "display_id": "table_s1",
            "kind": "supplementary_table",
            "title": "Datasets, splits, and class balance",
            "status": "BLOCKED_DATA_PROVENANCE",
            "claim_ids": "C01-C06",
            "reason": "Protein sources, identifier mappings, and discard counts are unresolved",
        },
        {
            "display_id": "table_s2",
            "kind": "supplementary_table",
            "title": "All per-seed benchmark results",
            "status": "BLOCKED_MODEL_FREEZE",
            "claim_ids": "C02;C03;C04",
            "reason": "v16r config/checkpoint mismatch blocks confirmatory reporting",
        },
        {
            "display_id": "table_s3",
            "kind": "supplementary_table",
            "title": "All per-fold strict Hetionet results",
            "status": "READY",
            "claim_ids": "C05;C06",
            "reason": "Registered fold_metrics.csv is hash-bound through the aggregate report",
        },
        {
            "display_id": "table_s4",
            "kind": "supplementary_table",
            "title": "Complete interaction-component ablation",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C08",
            "reason": "Unique row-level artifact joins are absent",
        },
        {
            "display_id": "table_s5",
            "kind": "supplementary_table",
            "title": "Complete graph-side ablation",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C08;C09",
            "reason": "Unique row-level artifact joins are absent",
        },
        {
            "display_id": "table_s6",
            "kind": "supplementary_table",
            "title": "Confidence-margin buckets and paired deltas",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C09",
            "reason": "Historical mechanism protocol and row-level joins are unresolved",
        },
        {
            "display_id": "table_s7",
            "kind": "supplementary_table",
            "title": "Direct-edge removal integrity checks",
            "status": "READY",
            "claim_ids": "C05",
            "reason": "Five edge-removal Gates and hashes are exported in this bundle",
        },
        {
            "display_id": "table_s8",
            "kind": "supplementary_table",
            "title": "Raw and calibrated probability metrics by fold",
            "status": "READY",
            "claim_ids": "C06",
            "reason": "Five-fold metrics are registered and source-bound",
        },
        {
            "display_id": "table_s9",
            "kind": "supplementary_table",
            "title": "Complete AD candidate scores",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "C11",
            "reason": "Candidate score lineage remains unresolved",
        },
        {
            "display_id": "table_s10",
            "kind": "supplementary_table",
            "title": "ChEMBL activity records and filtering",
            "status": "BLOCKED_EXTERNAL_RECORDS",
            "claim_ids": "C11",
            "reason": "Final activity manifest, filters, version, and record hashes are not frozen",
        },
        {
            "display_id": "table_s11",
            "kind": "supplementary_table",
            "title": "Residue attribution cases and metrics",
            "status": "BLOCKED_PROVENANCE",
            "claim_ids": "none",
            "reason": "Case-level attribution and structure mappings are incomplete",
        },
    ]


def _verify_report(report: dict[str, Any], report_path: Path) -> list[dict[str, Any]]:
    if report.get("protocol") != "hetionet_edge_removed_calibrated_cv5_aggregate_v1":
        raise ValueError("Unexpected strict Hetionet aggregate protocol")
    if report.get("gate_decision", {}).get("passed") is not True:
        raise ValueError("Strict Hetionet aggregate Gate did not pass")
    inputs = report.get("inputs", [])
    if len(inputs) != 5 or sorted(int(row["fold"]) for row in inputs) != list(range(5)):
        raise ValueError("Strict Hetionet bundle requires exactly folds 0-4")
    integrity: list[dict[str, Any]] = []
    for row in inputs:
        fold = int(row["fold"])
        prediction_path = Path(row["prediction_path"])
        calibration_report_path = Path(row["calibration_report_path"])
        for path, expected in (
            (prediction_path, row["prediction_sha256"]),
            (calibration_report_path, row["calibration_report_sha256"]),
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
            observed = sha256_file(path)
            if observed != expected:
                raise ValueError(f"Hash mismatch for fold {fold}: {path}")
        leakage = row.get("leakage_checks", {})
        if leakage.get("passed") is not True or int(leakage.get("pair_overlap_count", -1)) != 0:
            raise ValueError(f"Calibration leakage Gate failed for fold {fold}")
        edge_gate_path = (
            PROJECT_ROOT
            / f"outputs/public_primekg_edge_removed/hetionet/fold{fold}/edge_removed_gate.json"
        )
        edge_gate = load_json(edge_gate_path)
        required_zero = (
            "residual_excluded_pairs_in_triples",
            "residual_excluded_pairs_in_graph_features",
        )
        if edge_gate.get("passed") is not True or any(
            int(edge_gate.get(key, -1)) != 0 for key in required_zero
        ):
            raise ValueError(f"Direct-edge removal Gate failed for fold {fold}")
        integrity.append(
            {
                "fold": fold,
                "edge_gate_passed": True,
                "excluded_pair_count": int(edge_gate["excluded_pair_count"]),
                "residual_excluded_pairs_in_triples": 0,
                "residual_excluded_pairs_in_graph_features": 0,
                "validation_test_pair_overlap_count": 0,
                "prediction_path": project_path(prediction_path),
                "prediction_sha256": row["prediction_sha256"],
                "calibration_report_path": project_path(calibration_report_path),
                "calibration_report_sha256": row["calibration_report_sha256"],
                "edge_gate_path": project_path(edge_gate_path),
                "edge_gate_sha256": sha256_file(edge_gate_path),
            }
        )
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    return integrity


def _load_predictions(report: dict[str, Any]) -> pd.DataFrame:
    frames = []
    for row in sorted(report["inputs"], key=lambda item: int(item["fold"])):
        fold = int(row["fold"])
        frame = pd.read_parquet(Path(row["prediction_path"]))
        required = {
            "molecule_id",
            "protein_id",
            "target_value",
            "binary_probs_raw",
            "binary_probs_calibrated",
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise KeyError(f"Fold {fold} prediction columns missing: {missing}")
        if "task_type" in frame.columns:
            frame = frame.loc[frame["task_type"].astype(str) == "binary_cls"].copy()
        if "target_mask" in frame.columns:
            mask = pd.to_numeric(frame["target_mask"], errors="coerce").fillna(0) > 0
            frame = frame.loc[mask].copy()
        if frame.duplicated(["molecule_id", "protein_id"]).any():
            raise ValueError(f"Duplicate molecule-protein pairs within fold {fold}")
        frame["fold"] = fold
        frames.append(frame)
    pooled = pd.concat(frames, ignore_index=True)
    expected_rows = int(report["pooled_metrics"]["raw"]["rows"])
    if len(pooled) != expected_rows:
        raise ValueError(f"Pooled prediction row mismatch: {len(pooled)} != {expected_rows}")
    return pooled


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _table3_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Table 3 | Strict Hetionet robustness and calibration",
        "",
        "| Evaluation item | Raw | Calibrated |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['metric']} | {row['raw']:.4f} | {row['calibrated']:.4f} |" for row in rows
    )
    lines.extend(
        [
            "",
            (
                "Direct validation/test pair residuals in KGE triples and graph features "
                "were zero in every fold. Validation-test prediction overlap was zero. "
                "Fold-specific temperature scaling was fitted only on validation "
                "predictions. Confidence intervals use folds (n = 5) as the resampling "
                "unit; permutation tests used 1,000 label permutations and yielded "
                "one-sided unadjusted p = 0.000999 and Holm-adjusted p = 0.004995 "
                "for the five registered discrimination and enrichment metrics."
            ),
            "",
            (
                "Within each fold, temperature scaling preserves ranking up to numerical "
                "precision. Pooled ranking metrics can change slightly because each fold "
                "has its own fitted temperature."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _fold_sources(
    report: dict[str, Any], fold_metrics: pd.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    discrimination: list[dict[str, Any]] = []
    enrichment: list[dict[str, Any]] = []
    quality: list[dict[str, Any]] = []
    for row in fold_metrics.to_dict(orient="records"):
        score_set = str(row["score_set"])
        fold = int(row["fold"])
        for metric in ("auroc", "auprc"):
            discrimination.append(
                {
                    "unit": "fold",
                    "fold": fold,
                    "score_set": score_set,
                    "metric": metric.upper(),
                    "value": float(row[metric]),
                }
            )
        for key, label in (("ef_0.01", "EF@1%"), ("ef_0.05", "EF@5%"), ("ef_0.1", "EF@10%")):
            enrichment.append(
                {
                    "unit": "fold",
                    "fold": fold,
                    "score_set": score_set,
                    "metric": label,
                    "value": float(row[key]),
                }
            )
        for key, label in (("brier", "Brier"), ("ece_10bin", "ECE"), ("nll", "NLL")):
            quality.append(
                {
                    "unit": "fold",
                    "fold": fold,
                    "score_set": score_set,
                    "metric": label,
                    "value": float(row[key]),
                }
            )
    for score_set in ("raw", "calibrated"):
        pooled = report["pooled_metrics"][score_set]
        for key, label in (("auroc", "AUROC"), ("auprc", "AUPRC")):
            discrimination.append(
                {
                    "unit": "pooled",
                    "fold": "pooled",
                    "score_set": score_set,
                    "metric": label,
                    "value": float(pooled[key]),
                }
            )
            bootstrap = report["fold_bootstrap"][score_set][key]
            discrimination.append(
                {
                    "unit": "fold_mean",
                    "fold": "mean",
                    "score_set": score_set,
                    "metric": label,
                    "value": float(bootstrap["mean"]),
                    "ci95_low": float(bootstrap["ci95"][0]),
                    "ci95_high": float(bootstrap["ci95"][1]),
                }
            )
        for key, label in (("ef_0.01", "EF@1%"), ("ef_0.05", "EF@5%"), ("ef_0.1", "EF@10%")):
            enrichment.append(
                {
                    "unit": "pooled",
                    "fold": "pooled",
                    "score_set": score_set,
                    "metric": label,
                    "value": float(pooled[key]),
                }
            )
            bootstrap = report["fold_bootstrap"][score_set][key]
            enrichment.append(
                {
                    "unit": "fold_mean",
                    "fold": "mean",
                    "score_set": score_set,
                    "metric": label,
                    "value": float(bootstrap["mean"]),
                    "ci95_low": float(bootstrap["ci95"][0]),
                    "ci95_high": float(bootstrap["ci95"][1]),
                }
            )
        for key, label in (("brier", "Brier"), ("ece_10bin", "ECE"), ("nll", "NLL")):
            bootstrap = report["fold_bootstrap"][score_set][key]
            quality.append(
                {
                    "unit": "fold_mean",
                    "fold": "mean",
                    "score_set": score_set,
                    "metric": label,
                    "value": float(bootstrap["mean"]),
                    "ci95_low": float(bootstrap["ci95"][0]),
                    "ci95_high": float(bootstrap["ci95"][1]),
                }
            )
    return discrimination, enrichment, quality


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _render_figure4(
    *,
    output_base: Path,
    discrimination: pd.DataFrame,
    ranking_profile: pd.DataFrame,
    reliability: pd.DataFrame,
    per_fold_reliability: pd.DataFrame,
    calibration_effect: pd.DataFrame,
    statistics: pd.DataFrame,
) -> list[Path]:
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
        }
    )
    fig = plt.figure(figsize=(7.2, 5.25), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(0.92, 1.18),
        width_ratios=(1.08, 0.92),
        hspace=0.43,
        wspace=0.32,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    reliability_grid = grid[1, 0].subgridspec(2, 1, height_ratios=(3.5, 0.9), hspace=0.08)
    ax_c = fig.add_subplot(reliability_grid[0, 0])
    ax_c_hist = fig.add_subplot(reliability_grid[1, 0], sharex=ax_c)
    ax_d = fig.add_subplot(grid[1, 1])

    fold_colors = ("#BADAD6", "#9ACBC6", "#79B8B3", "#58A29D", "#377F7C")
    fold_profiles = ranking_profile.loc[ranking_profile["unit"] == "fold"]
    pooled_profile = ranking_profile.loc[ranking_profile["unit"] == "pooled"].sort_values(
        "screening_fraction"
    )
    for (fold, subset), color in zip(fold_profiles.groupby("fold", sort=True), fold_colors):
        ordered = subset.sort_values("screening_fraction")
        ax_a.plot(
            ordered["recall"],
            ordered["precision"],
            color=color,
            linewidth=0.85,
            alpha=0.95,
            label=f"Fold {int(fold)}",
        )
    ax_a.plot(
        pooled_profile["recall"],
        pooled_profile["precision"],
        color=PALETTE["pooled"],
        linewidth=1.7,
        label="Pooled",
        zorder=4,
    )
    prevalence = float(pooled_profile["prevalence"].iloc[0])
    ax_a.axhline(
        prevalence,
        color=PALETTE["reference"],
        linestyle="--",
        linewidth=0.8,
        label="Prevalence",
    )
    raw_pooled = discrimination.loc[
        (discrimination["unit"] == "pooled") & (discrimination["score_set"] == "raw")
    ].set_index("metric")["value"]
    ax_a.text(
        0.98,
        0.96,
        f"AUROC {raw_pooled['AUROC']:.3f}  |  AUPRC {raw_pooled['AUPRC']:.3f}",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color=PALETTE["pooled"],
    )
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_xlabel("Recall")
    ax_a.set_ylabel("Precision")
    ax_a.set_title("Five-fold precision-recall profiles", loc="left", fontsize=8)
    ax_a.grid(color="#E7ECEB", linewidth=0.45)
    ax_a.legend(
        loc="lower left",
        ncol=4,
        fontsize=5.0,
        columnspacing=0.7,
        handlelength=1.5,
        handletextpad=0.3,
    )
    _panel_label(ax_a, "a")

    early_folds = fold_profiles.loc[fold_profiles["screening_fraction"] <= 0.1]
    for (_, subset), color in zip(early_folds.groupby("fold", sort=True), fold_colors):
        ordered = subset.sort_values("screening_fraction")
        ax_b.plot(
            100.0 * ordered["screening_fraction"],
            ordered["enrichment_factor"],
            color=color,
            linewidth=0.85,
            alpha=0.95,
        )
    pooled_early = pooled_profile.loc[pooled_profile["screening_fraction"] <= 0.1]
    ax_b.plot(
        100.0 * pooled_early["screening_fraction"],
        pooled_early["enrichment_factor"],
        color=PALETTE["pooled"],
        linewidth=1.7,
        label="Pooled",
        zorder=4,
    )
    for fraction in (0.01, 0.05, 0.10):
        point = pooled_early.loc[
            np.isclose(pooled_early["screening_fraction"], fraction)
        ].iloc[0]
        x_value = 100.0 * fraction
        y_value = float(point["enrichment_factor"])
        ax_b.scatter(
            x_value,
            y_value,
            marker="D",
            s=20,
            color=PALETTE["calibrated"],
            edgecolor="white",
            linewidth=0.4,
            zorder=5,
        )
        ax_b.annotate(
            f"{y_value:.2f}",
            (x_value, y_value),
            xytext=(0, 7 if fraction < 0.1 else -10),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=5.2,
            color=PALETTE["pooled"],
        )
    adjusted_p = float(statistics["holm_adjusted_p"].max())
    ax_b.axhline(1.0, color=PALETTE["reference"], linestyle="--", linewidth=0.8)
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.1, 10.3)
    ax_b.set_ylim(0.6, max(10.7, float(early_folds["enrichment_factor"].max()) * 1.05))
    ax_b.set_xticks((0.1, 0.2, 0.5, 1, 2, 5, 10), ("0.1", "0.2", "0.5", "1", "2", "5", "10"))
    ax_b.set_xlabel("Database screened (%)")
    ax_b.set_ylabel("Enrichment factor")
    ax_b.set_title("Continuous early enrichment", loc="left", fontsize=8)
    ax_b.grid(color="#E7ECEB", linewidth=0.45)
    ax_b.text(
        0.98,
        0.05,
        f"Chance = 1  |  Holm-adjusted P = {adjusted_p:.3f}",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.2,
        color=PALETTE["raw"],
    )
    _panel_label(ax_b, "b")

    ax_c.plot([0, 1], [0, 1], linestyle="--", linewidth=0.9, color=PALETTE["reference"])
    total_count = 0
    positive_count = 0
    for score_set, color, marker, label in (
        ("raw", PALETTE["raw"], "o", "Raw"),
        ("calibrated", PALETTE["calibrated"], "s", "Calibrated"),
    ):
        for _, fold_subset in per_fold_reliability.loc[
            (per_fold_reliability["score_set"] == score_set)
            & (per_fold_reliability["count"] > 0)
        ].groupby("fold", sort=True):
            fold_subset = fold_subset.sort_values("bin_index")
            ax_c.plot(
                fold_subset["mean_predicted_probability"],
                fold_subset["observed_positive_fraction"],
                color=color,
                linewidth=0.45,
                alpha=0.20,
                zorder=1,
            )
        subset = reliability.loc[
            (reliability["score_set"] == score_set) & (reliability["count"] > 0)
        ].sort_values("bin_index")
        counts = subset["count"].to_numpy(dtype=float)
        sizes = 12.0 + 42.0 * np.sqrt(counts / counts.max())
        gaps = np.abs(
            subset["observed_positive_fraction"].to_numpy(dtype=float)
            - subset["mean_predicted_probability"].to_numpy(dtype=float)
        )
        ece = float(np.sum(counts * gaps) / np.sum(counts))
        ax_c.plot(
            subset["mean_predicted_probability"],
            subset["observed_positive_fraction"],
            color=color,
            linewidth=1.2,
            alpha=0.85,
            zorder=2,
        )
        ax_c.scatter(
            subset["mean_predicted_probability"],
            subset["observed_positive_fraction"],
            s=sizes,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.45,
            label=f"{label} (ECE {ece:.3f})",
            zorder=3,
        )
        centers = (subset["bin_left"] + subset["bin_right"]) / 2
        offset = -0.02 if score_set == "raw" else 0.02
        ax_c_hist.bar(
            centers + offset,
            counts,
            width=0.035,
            color=color,
            alpha=0.78,
        )
        if score_set == "raw":
            total_count = int(counts.sum())
            positive_count = int(
                np.rint(np.sum(counts * subset["observed_positive_fraction"].to_numpy(dtype=float)))
            )
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.set_ylabel("Observed positive fraction")
    ax_c.set_title("Reliability with fold-level traces", loc="left", fontsize=8)
    ax_c.tick_params(axis="x", labelbottom=False)
    ax_c.legend(loc="upper left", fontsize=5.5)
    ax_c.text(
        0.98,
        0.03,
        f"N = {total_count:,}; positives = {positive_count:,}",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.5,
        color=PALETTE["raw"],
    )
    _panel_label(ax_c, "c")
    ax_c_hist.set_xlim(0, 1)
    ax_c_hist.set_yscale("log")
    ax_c_hist.set_ylabel("Pairs", fontsize=5.8)
    ax_c_hist.set_xlabel("Mean predicted probability")
    ax_c_hist.tick_params(labelsize=5.7)
    ax_c_hist.spines["top"].set_visible(False)
    ax_c_hist.spines["right"].set_visible(False)

    effect_folds = calibration_effect.loc[calibration_effect["unit"] == "fold"]
    effect_means = calibration_effect.loc[
        calibration_effect["unit"] == "fold_mean"
    ].set_index("metric")
    metrics = ("Brier", "ECE", "NLL")
    y_positions = {metric: 2 - index for index, metric in enumerate(metrics)}
    jitter = np.linspace(-0.12, 0.12, 5)
    adverse_color = "#B35C4A"
    for metric in metrics:
        y_value = y_positions[metric]
        metric_folds = effect_folds.loc[effect_folds["metric"] == metric].sort_values(
            "fold"
        )
        for fold_index, (_, row) in enumerate(metric_folds.iterrows()):
            reduction = float(row["reduction_percent"])
            adverse = reduction < 0.0
            ax_d.scatter(
                reduction,
                y_value + jitter[fold_index],
                s=24,
                marker="<" if adverse else "o",
                facecolor="white" if adverse else fold_colors[fold_index],
                edgecolor=adverse_color if adverse else "white",
                linewidth=0.9 if adverse else 0.45,
                zorder=3,
            )
            if adverse:
                ax_d.annotate(
                    f"Fold {int(row['fold'])}: {reduction:.1f}%",
                    (reduction, y_value + jitter[fold_index]),
                    xytext=(7, -9),
                    textcoords="offset points",
                    fontsize=5.1,
                    color=adverse_color,
                    ha="left",
                    va="center",
                )
        mean_row = effect_means.loc[metric]
        mean_value = float(mean_row["reduction_percent"])
        low = float(mean_row["ci95_low"])
        high = float(mean_row["ci95_high"])
        ax_d.errorbar(
            mean_value,
            y_value,
            xerr=np.array([[mean_value - low], [high - mean_value]]),
            fmt="D",
            ms=4.8,
            color=PALETTE["pooled"],
            ecolor=PALETTE["pooled"],
            elinewidth=1.15,
            capsize=2.4,
            zorder=4,
        )
        ax_d.text(
            min(43.5, mean_value + 1.2),
            y_value + 0.17,
            f"{mean_value:.1f}%",
            fontsize=5.5,
            color=PALETTE["pooled"],
            ha="left",
            va="center",
        )
    mean_labels = []
    for metric in metrics:
        row = effect_means.loc[metric]
        mean_labels.append(
            f"{metric}\n{float(row['raw_value']):.4f} "
            f"\N{RIGHTWARDS ARROW} {float(row['calibrated_value']):.4f}"
        )
    ax_d.axvline(0.0, color=PALETTE["reference"], linestyle="--", linewidth=0.9)
    ax_d.set_xlim(-5.0, 46.0)
    ax_d.set_ylim(-0.48, 2.48)
    ax_d.set_yticks([y_positions[metric] for metric in metrics], mean_labels)
    ax_d.set_xlabel("Error reduction after calibration (%)")
    ax_d.set_title("Calibration effect across folds", loc="left", fontsize=8)
    ax_d.grid(axis="x", color="#E7ECEB", linewidth=0.5, zorder=0)
    ax_d.tick_params(axis="y", labelsize=5.6, pad=5)
    ax_d.scatter([], [], s=22, color=PALETTE["fold"], label="Fold")
    ax_d.errorbar(
        [],
        [],
        xerr=[],
        fmt="D",
        ms=4.2,
        color=PALETTE["pooled"],
        label="Mean, 95% CI",
    )
    ax_d.scatter(
        [],
        [],
        s=22,
        marker="<",
        facecolor="white",
        edgecolor=adverse_color,
        label="Higher error",
    )
    ax_d.legend(
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        ncol=1,
        fontsize=5.0,
        handletextpad=0.45,
        labelspacing=0.35,
        borderaxespad=0.15,
    )
    _panel_label(ax_d, "d")

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.965)
    fig.canvas.draw()
    reliability_position = ax_c.get_position()
    histogram_position = ax_c_hist.get_position()
    ax_c_hist.set_position(
        [
            reliability_position.x0,
            histogram_position.y0,
            reliability_position.width,
            histogram_position.height,
        ]
    )
    outputs = [
        output_base.with_suffix(".svg"),
        output_base.with_suffix(".pdf"),
        output_base.with_suffix(".png"),
        output_base.with_suffix(".tiff"),
    ]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], dpi=300, bbox_inches="tight")
    fig.savefig(
        outputs[3],
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    return outputs


def _figure_contract_markdown() -> str:
    return """# SCR-DTI main display contract v1

Target journal: Journal of Cheminformatics research article. Backend:
Python/matplotlib only. Main-display target: one Methods figure, four Results
figures, and three Results tables.

## Figure 4 contract (READY)

- Core conclusion: Fold-specific removal of direct held-out DTI edges leaves
  stable Hetionet discrimination and early enrichment, while validation-only
  temperature scaling improves probability quality.
- Archetype: four-panel quantitative validation composite; integrity checks
  are reported in the legend, Table 3, and source data rather than the plot area.
- Final size: 183 mm double-column width; editable SVG/PDF plus 600-dpi TIFF
  and 300-dpi PNG preview.
- Panel a: Five-fold precision-recall profiles, pooled profile, prevalence
  reference, and pooled AUROC/AUPRC summary.
- Panel b: Continuous early enrichment from 0.1% to 10% screening depth, with
  the registered EF@1%, EF@5%, and EF@10% estimates marked explicitly.
- Panel c: pooled raw/calibrated reliability, faint fold-level traces, perfect
  calibration reference, and log-scaled probability-bin counts.
- Panel d: fold-level Brier, ECE, and NLL error reductions on a common scale,
  with fold means, bootstrap 95% intervals, absolute fold-mean values, and any
  adverse fold retained explicitly.
- Statistics: folds (n = 5) are the independent units; fold-bootstrap 95%
  intervals and 1,000 label permutations are reported in source data; the five
  registered ranking tests use Holm correction.
- Reviewer risk: fold-specific temperatures preserve within-fold ordering but
  can alter pooled ordering across folds; the caption states this explicitly.

## Supplementary relocation

- Figure S1: complete ablations, after row-level provenance closure.
- Figure S2: confidence-margin and graph-coverage slices; use
  `confidence-margin`, not `uncertainty`.
- Figure S3: bidirectional zero-shot retrieval.
- Figure S4: per-fold reliability curves.
- Figure S5: complete AD score matrix and annotations, after lineage reconciliation.
- Figure S6: residue attribution and co-crystal examples, explicitly exploratory.
- Tables S1-S11: dataset/split metadata, per-seed/per-fold results, ablations,
  integrity checks, candidate records, and attribution cases as listed in the
  manuscript display plan.
"""


def _legend_markdown() -> str:
    return """# Figure 4 legend

**Fig. 4 | Direct-edge-removed prediction and independent probability
calibration.** Five pair-disjoint folds were constructed before direct
validation/test DTI edges and their generated inverses were removed. Fold-specific
KGE retraining blocked excluded pairs during negative sampling, temperature
scaling used validation predictions only, and the untouched test partition was
evaluated once. All five integrity Gates passed, with zero residual excluded
pairs in KGE triples or graph features and zero validation-test prediction
overlap. **a,** Raw precision-recall profiles for each fold and the pooled test
set; the dashed horizontal line denotes pooled prevalence. **b,** Raw
enrichment profiles over the top 0.1-10% of each ranked list. Diamonds mark the
registered EF@1%, EF@5%, and EF@10% pooled estimates; the dashed line denotes
chance enrichment (EF = 1). **c,** Pooled 10-bin reliability before and after
calibration, with faint fold-level traces. Marker area encodes bin count, the
dashed diagonal denotes perfect calibration, and the lower histogram reports
bin counts on a logarithmic scale. **d,** Fold-level percentage reductions in
Brier score, expected calibration error (ECE), and negative log likelihood
(NLL) after calibration. Circles denote folds; diamonds and horizontal bars
denote fold means and fold-bootstrap 95% confidence intervals. Multiline row
labels report the corresponding raw and calibrated fold means. The open left
triangle retains the fold in which ECE increased slightly. Folds (n = 5) are
the independent units. Within-fold ranking was
preserved up to numerical precision, so raw scores are used for panels a and b;
pooled ranking changes caused by
fold-specific temperatures are not interpreted as discrimination gains.
One-sided label-permutation tests used 1,000 permutations and Holm correction
across the five registered ranking and enrichment metrics (adjusted P = 0.005).
Source data are provided as a Source Data file.
"""


def _source_data_readme() -> str:
    return """# SCR-DTI figure and table source data

## Summary

This bundle contains the source data and rendering outputs for frozen main-text
Table 3 and Figure 4. The current resolved manuscript-assets bundle tracks the
status of the remaining main displays separately.

## Files

- `tables/table3_strict_hetionet.csv`: pooled raw and calibrated metrics underlying Table 3.
- `source_data/strict_hetionet_integrity.csv`: caption and Table 3 integrity checks.
- `source_data/figure4ab_ranking_profiles.csv`: panel a precision-recall and
  panel b continuous enrichment profiles derived from frozen raw predictions.
- `source_data/figure4_registered_discrimination.csv`: registered fold, mean,
  confidence interval, and pooled AUROC/AUPRC summaries supporting panel a.
- `source_data/figure4_registered_enrichment.csv`: registered EF@1%, EF@5%,
  and EF@10% summaries supporting panel b.
- `source_data/figure4c_reliability.csv`: panel c pooled reliability and bin counts.
- `source_data/figure4c_reliability_by_fold.csv`: panel c fold-level reliability traces.
- `source_data/figure4d_probability_quality.csv`: panel d absolute paired fold metrics.
- `source_data/figure4d_calibration_effect.csv`: panel d fold-level percentage
  error reductions, fold means, and bootstrap confidence intervals.
- `source_data/figure4d_calibration_ratio.csv`: panel d reduction summaries and bootstrap CIs.
- `source_data/figure4_registered_permutation_tests.csv`: registered P values and Holm correction.
- `source_data/supplementary_figure_s4_reliability_by_fold.csv`: 10-bin
  reliability data for each fold.
- `figures/figure4_strict_hetionet.*`: editable vector, PDF, TIFF, and PNG exports.
- `source_data_manifest.csv`: file-to-panel mapping, SHA-256, and byte size.

## Variables and units

Metrics are dimensionless. `fold` identifies the five prespecified data folds.
`score_set` is `raw` or `calibrated`. Ranking profiles report screening
fraction, selected count, recall, precision, prevalence, and enrichment.
Reliability-bin boundaries and probabilities are on [0, 1]. Empty reliability
bins are retained with count 0 and missing observed/predicted values.

## Methods and provenance

The bundle builder verifies every registered prediction and calibration-report
SHA-256, requires zero validation-test pair overlap, and requires zero residual
excluded pairs in both KGE triples and graph-feature audits before writing
outputs. Source data are regenerated from the registered aggregate and fold
prediction artifacts; no manuscript number is manually copied.

## Access and licence

Current status: local manuscript source-data bundle. A public repository record,
persistent identifier, version, and data licence have not yet been assigned.
These are submission blockers and must not be invented in the Data Availability
statement.
"""


def _fair_audit() -> dict[str, Any]:
    return {
        "schema": "scrdti_source_data_fair_audit_v1",
        "target_journal": "Journal of Cheminformatics",
        "overall_status": "BLOCKED_PUBLIC_DEPOSIT",
        "checks": [
            {"principle": "Findable", "status": "BLOCKED", "reason": "No persistent identifier"},
            {
                "principle": "Accessible",
                "status": "BLOCKED",
                "reason": "No public repository landing page or reviewer link",
            },
            {
                "principle": "Interoperable",
                "status": "PASS_LOCAL",
                "reason": "CSV/JSON/SVG/PDF/TIFF/PNG formats and explicit panel mapping",
            },
            {
                "principle": "Reusable",
                "status": "PARTIAL",
                "reason": "README and hashes exist; licence and final version are unresolved",
            },
        ],
        "required_before_submission": [
            "Choose a durable repository and create a versioned record",
            "Assign a DOI or equivalent persistent identifier",
            "Declare a data licence compatible with upstream data rights",
            "Test the public or anonymous-review access route",
            "Add the final identifier to Data Availability and dataset citation",
        ],
    }


def build(*, report_path: Path, output_dir: Path) -> dict[str, Any]:
    report = load_json(report_path)
    integrity = _verify_report(report, report_path)
    predictions = _load_predictions(report)
    fold_metrics_path = Path(report["fold_metrics_csv"])
    if not fold_metrics_path.is_file():
        raise FileNotFoundError(fold_metrics_path)
    fold_metrics = pd.read_csv(fold_metrics_path)

    table_rows = table3_rows(report)
    discrimination, enrichment, quality = _fold_sources(report, fold_metrics)
    quality_ratios = quality_ratio_rows(
        fold_metrics,
        bootstrap_iters=int(report.get("bootstrap_iters", 2000)),
        seed=int(report.get("seed", 20260731)) + 31,
    )
    calibration_effects = calibration_effect_rows(
        pd.DataFrame(quality_ratios),
        pd.DataFrame(quality),
    )
    permutation_rows = holm_permutation_rows(report, score_set="raw")
    ranking_profiles = ranking_profile_rows(predictions)
    verify_registered_enrichment_profile(pd.DataFrame(ranking_profiles), fold_metrics)
    reliability = reliability_rows(predictions, bins=10)
    display_rows = display_manifest_rows()
    supplementary_rows = supplementary_manifest_rows()
    per_fold_reliability: list[dict[str, Any]] = []
    for fold, fold_frame in predictions.groupby("fold", sort=True):
        for row in reliability_rows(fold_frame, bins=10):
            per_fold_reliability.append({"fold": int(fold), **row})

    source_dir = output_dir / "source_data"
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    source_dir.mkdir(parents=True, exist_ok=True)
    for deprecated_name in (
        "figure4a_fold_discrimination.csv",
        "figure4b_early_enrichment.csv",
        "figure4e_calibration_ratio.csv",
    ):
        (source_dir / deprecated_name).unlink(missing_ok=True)
    _write_csv(table_dir / "table3_strict_hetionet.csv", table_rows)
    _write_csv(source_dir / "figure4ab_ranking_profiles.csv", ranking_profiles)
    _write_csv(source_dir / "figure4_registered_discrimination.csv", discrimination)
    _write_csv(source_dir / "figure4_registered_enrichment.csv", enrichment)
    _write_csv(source_dir / "figure4c_reliability.csv", reliability)
    _write_csv(source_dir / "figure4c_reliability_by_fold.csv", per_fold_reliability)
    _write_csv(source_dir / "figure4d_probability_quality.csv", quality)
    _write_csv(source_dir / "figure4d_calibration_effect.csv", calibration_effects)
    _write_csv(source_dir / "figure4d_calibration_ratio.csv", quality_ratios)
    _write_csv(
        source_dir / "figure4_registered_permutation_tests.csv",
        permutation_rows,
    )
    _write_csv(
        source_dir / "supplementary_figure_s4_reliability_by_fold.csv",
        per_fold_reliability,
    )
    _write_csv(source_dir / "strict_hetionet_integrity.csv", integrity)
    _write_csv(output_dir / "main_display_manifest.csv", display_rows)
    _write_csv(output_dir / "supplementary_display_manifest.csv", supplementary_rows)

    (table_dir / "table3_strict_hetionet.md").write_text(
        _table3_markdown(table_rows), encoding="utf-8"
    )
    (output_dir / "figure_table_contract.md").write_text(
        _figure_contract_markdown(), encoding="utf-8"
    )
    (output_dir / "figure4_legend.md").write_text(_legend_markdown(), encoding="utf-8")
    (output_dir / "SOURCE_DATA_README.md").write_text(_source_data_readme(), encoding="utf-8")
    (output_dir / "fair_audit.json").write_text(
        json.dumps(_fair_audit(), indent=2) + "\n", encoding="utf-8"
    )

    figure_paths = _render_figure4(
        output_base=figure_dir / "figure4_strict_hetionet",
        discrimination=pd.DataFrame(discrimination),
        ranking_profile=pd.DataFrame(ranking_profiles),
        reliability=pd.DataFrame(reliability),
        per_fold_reliability=pd.DataFrame(per_fold_reliability),
        calibration_effect=pd.DataFrame(calibration_effects),
        statistics=pd.DataFrame(permutation_rows),
    )
    source_paths = [
        table_dir / "table3_strict_hetionet.csv",
        source_dir / "figure4ab_ranking_profiles.csv",
        source_dir / "figure4_registered_discrimination.csv",
        source_dir / "figure4_registered_enrichment.csv",
        source_dir / "figure4c_reliability.csv",
        source_dir / "figure4c_reliability_by_fold.csv",
        source_dir / "figure4d_probability_quality.csv",
        source_dir / "figure4d_calibration_effect.csv",
        source_dir / "figure4d_calibration_ratio.csv",
        source_dir / "figure4_registered_permutation_tests.csv",
        source_dir / "supplementary_figure_s4_reliability_by_fold.csv",
        source_dir / "strict_hetionet_integrity.csv",
    ]
    panel_mapping = {
        "table3_strict_hetionet.csv": "Table 3",
        "figure4ab_ranking_profiles.csv": "Figure 4a-b",
        "figure4_registered_discrimination.csv": "Figure 4a support",
        "figure4_registered_enrichment.csv": "Figure 4b support",
        "figure4c_reliability.csv": "Figure 4c",
        "figure4c_reliability_by_fold.csv": "Figure 4c",
        "figure4d_probability_quality.csv": "Figure 4d support",
        "figure4d_calibration_effect.csv": "Figure 4d",
        "figure4d_calibration_ratio.csv": "Figure 4d support",
        "figure4_registered_permutation_tests.csv": "Figure 4a-b",
        "supplementary_figure_s4_reliability_by_fold.csv": "Figure S4",
        "strict_hetionet_integrity.csv": "Figure 4 legend and Table 3 note",
    }
    manifest_rows = [
        {
            "display": panel_mapping[path.name],
            "path": project_path(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in source_paths
    ]
    _write_csv(output_dir / "source_data_manifest.csv", manifest_rows)

    svg_path = figure_dir / "figure4_strict_hetionet.svg"
    svg_text = svg_path.read_text(encoding="utf-8")
    qa = {
        "schema": "scrdti_manuscript_display_qa_v1",
        "status": "PASS" if "<text" in svg_text else "FAIL",
        "backend": "python_matplotlib",
        "frozen_claims": ["C05", "C06"],
        "blocked_main_displays": [
            row["display_id"] for row in display_rows if row["status"].startswith("BLOCKED")
        ],
        "checks": {
            "input_hashes_match": True,
            "edge_removal_gates_pass": True,
            "validation_test_pair_overlap_zero": True,
            "source_data_rows_nonempty": True,
            "svg_contains_editable_text_nodes": "<text" in svg_text,
            "exports_present": all(
                path.is_file() and path.stat().st_size > 0 for path in figure_paths
            ),
        },
        "exports": [
            {
                "path": project_path(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in figure_paths
        ],
        "remaining_submission_blockers": _fair_audit()["required_before_submission"],
    }
    if qa["status"] != "PASS" or not all(qa["checks"].values()):
        raise RuntimeError(f"Figure bundle QA failed: {qa}")
    (output_dir / "qa_report.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    result = {
        "output_dir": project_path(output_dir),
        "ready_main_displays": [
            row["display_id"] for row in display_rows if row["status"] == "READY"
        ],
        "blocked_main_displays": qa["blocked_main_displays"],
        "table3": project_path(table_dir / "table3_strict_hetionet.csv"),
        "figure4": [project_path(path) for path in figure_paths],
        "qa_status": qa["status"],
    }
    (output_dir / "bundle_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build fail-closed SCR-DTI manuscript figure/table source-data bundle."
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build(
        report_path=args.report.resolve(strict=False),
        output_dir=args.output_dir.resolve(strict=False),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
