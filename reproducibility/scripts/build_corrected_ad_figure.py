#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECOVERY_DIR = PROJECT_ROOT / "outputs/reports/manuscript_provenance_recovery_v1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/reports/ad_figure5_corrected_v1"
EVIDENCE_PATH = (
    PROJECT_ROOT / ".worktrees/ad-case-study-4-6/outputs/reports/scrdti_ad_case_study_final/"
    "scrdti_ad_case_study_evidence_mappable.csv"
)
OLD_SCORES_PATH = (
    PROJECT_ROOT / ".worktrees/ad-case-study-4-6/outputs/reports/scrdti_ad_case_study_final/"
    "ad_panel_candidate_scrdti_scores.csv"
)
PALETTE = {
    "teal": "#177E89",
    "teal_dark": "#0B4F57",
    "coral": "#C85C5C",
    "gold": "#C59A3D",
    "grey": "#767676",
    "light": "#F2F4F3",
    "black": "#222222",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve(strict=False)),
        "sha256": sha256_file(path) if path.is_file() else None,
        "status": "RESOLVED" if path.is_file() else "MISSING",
    }


def _load_gate() -> dict[str, Any]:
    return json.loads((RECOVERY_DIR / "gate_decision.json").read_text(encoding="utf-8"))


def build_source_data(output_dir: Path) -> dict[str, Path]:
    gate = _load_gate()
    if gate.get("decision") != "PASS_CORRECTED_OUTPUTS":
        raise RuntimeError("Corrected manuscript recovery gate has not passed")
    recovery = json.loads((RECOVERY_DIR / "recovery_report.json").read_text(encoding="utf-8"))
    ad_record = recovery["ad_case"]
    if ad_record["corrected_replay_validation"]["status"] != "MATCH":
        raise RuntimeError("Corrected AD prediction lineage is not exact-load MATCH")

    manifest_path = RECOVERY_DIR / "ad_case/ad_panel_candidate_manifest.parquet"
    prediction_path = RECOVERY_DIR / "replays/ad_case/predictions.parquet"
    config_path = Path(ad_record["recovered_config"]["path"])
    checkpoint_path = Path(ad_record["checkpoint"]["path"])
    manifest = pd.read_parquet(manifest_path)
    predictions = pd.read_parquet(prediction_path)
    keys = ["molecule_id", "protein_id"]
    if manifest.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError("AD candidate artifacts contain duplicate pair identities")
    scores = manifest.merge(
        predictions[keys + ["binary_logits", "binary_probs"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )
    if len(scores) != 120 or scores["binary_probs"].isna().any():
        raise ValueError("Expected 120 completely scored AD drug-target pairs")
    scores = scores.rename(columns={"binary_probs": "scrdti_score"})
    scores["rank_within_drug"] = scores.groupby("drug")["scrdti_score"].rank(
        ascending=False, method="min"
    )
    scores["percentile_within_drug"] = scores.groupby("drug")["scrdti_score"].rank(
        ascending=True, pct=True
    )

    evidence = pd.read_csv(EVIDENCE_PATH)
    evidence = evidence.rename(columns={"target": "target_symbol"})
    annotated = scores.merge(
        evidence[
            [
                "drug",
                "target_symbol",
                "evidence_category",
                "support_type",
                "brief_rationale",
                "source_label",
                "source_url",
                "is_canonical_anchor",
                "is_representative_hypothesis",
            ]
        ],
        on=["drug", "target_symbol"],
        how="left",
        validate="one_to_one",
    )
    annotated["role"] = np.select(
        [
            annotated["is_canonical_anchor"].fillna(False),
            annotated["is_representative_hypothesis"].fillna(False),
        ],
        ["Established pharmacology", "Prioritised hypothesis"],
        default="Panel comparison",
    )
    annotated["external_support"] = np.where(
        annotated["source_url"].notna(), annotated["support_type"].fillna("literature"), "none"
    )

    old = pd.read_csv(OLD_SCORES_PATH)[["drug", "target", "scrdti_score"]].rename(
        columns={"target": "target_symbol", "scrdti_score": "historical_score"}
    )
    comparison = annotated.merge(
        old, on=["drug", "target_symbol"], how="left", validate="one_to_one"
    )
    comparison["corrected_minus_historical"] = (
        comparison["scrdti_score"] - comparison["historical_score"]
    )

    representatives = annotated[
        annotated["role"].isin(["Established pharmacology", "Prioritised hypothesis"])
    ].copy()
    representatives = representatives.sort_values(["role", "scrdti_score"], ascending=[True, False])
    representatives = pd.concat(
        [
            representatives[representatives["role"] == "Established pharmacology"].head(4),
            representatives[representatives["role"] == "Prioritised hypothesis"].head(5),
        ],
        ignore_index=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "source_data/figure5a_score_matrix.csv"
    representative_path = output_dir / "source_data/figure5b_ranked_pairs.csv"
    evidence_path = output_dir / "source_data/figure5c_evidence_panel.csv"
    comparison_path = output_dir / "source_data/ad_score_correction_audit.csv"
    ledger_path = output_dir / "ad_pair_provenance_ledger.csv"
    score_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(score_path, index=False)
    representatives.to_csv(representative_path, index=False)
    representatives[
        [
            "drug",
            "target_symbol",
            "scrdti_score",
            "role",
            "external_support",
            "evidence_category",
            "source_label",
        ]
    ].to_csv(evidence_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    ledger = annotated[["drug", "target_symbol", *keys, "scrdti_score"]].copy()
    for name, path in {
        "config": config_path,
        "checkpoint": checkpoint_path,
        "prediction": prediction_path,
        "candidate_manifest": manifest_path,
        "evidence": EVIDENCE_PATH,
    }.items():
        ledger[f"{name}_path"] = str(path.resolve(strict=False))
        ledger[f"{name}_sha256"] = sha256_file(path)
    ledger.to_csv(ledger_path, index=False)
    return {
        "scores": score_path,
        "representatives": representative_path,
        "evidence": evidence_path,
        "comparison": comparison_path,
        "ledger": ledger_path,
    }


def render_figure(source_paths: dict[str, Path], output_dir: Path) -> dict[str, Path]:
    scores = pd.read_csv(source_paths["scores"])
    representatives = pd.read_csv(source_paths["representatives"])
    evidence = pd.read_csv(source_paths["evidence"])
    drugs = list(dict.fromkeys(scores["drug"]))
    targets = list(dict.fromkeys(scores["target_symbol"]))
    matrix = scores.pivot(index="drug", columns="target_symbol", values="scrdti_score").loc[
        drugs, targets
    ]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    fig = plt.figure(figsize=(7.2, 7.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], width_ratios=[1.45, 1.0])
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    image = ax_a.imshow(matrix.to_numpy(), cmap="GnBu", vmin=0, vmax=1, aspect="auto")
    ax_a.set_xticks(range(len(targets)), targets, rotation=45, ha="right", fontsize=6.5)
    ax_a.set_yticks(range(len(drugs)), drugs, fontsize=6.5)
    ax_a.tick_params(length=0)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    evidence_lookup = scores.set_index(["drug", "target_symbol"])
    for i, drug in enumerate(drugs):
        for j, target in enumerate(targets):
            row = evidence_lookup.loc[(drug, target)]
            if row["role"] == "Established pharmacology":
                ax_a.scatter(
                    j,
                    i,
                    s=22,
                    facecolors="none",
                    edgecolors=PALETTE["black"],
                    linewidths=0.8,
                )
            elif row["role"] == "Prioritised hypothesis":
                ax_a.scatter(
                    j,
                    i,
                    s=24,
                    marker="D",
                    facecolors=PALETTE["coral"],
                    edgecolors="white",
                    linewidths=0.4,
                )
    colorbar = fig.colorbar(image, ax=ax_a, fraction=0.025, pad=0.015)
    colorbar.set_label("SCR-DTI score", fontsize=7)
    colorbar.ax.tick_params(labelsize=6)
    ax_a.set_title("AD-centred candidate score matrix", loc="left", fontsize=8, fontweight="bold")

    plot = representatives.sort_values("scrdti_score", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot))
    colors = [
        PALETTE["teal"] if role == "Established pharmacology" else PALETTE["coral"]
        for role in plot["role"]
    ]
    ax_b.hlines(y, 0, plot["scrdti_score"], color=colors, linewidth=1.2, alpha=0.8)
    ax_b.scatter(plot["scrdti_score"], y, c=colors, s=28, zorder=3)
    labels = [f"{drug} - {target}" for drug, target in zip(plot["drug"], plot["target_symbol"])]
    ax_b.set_yticks(y, labels, fontsize=6.3)
    ax_b.set_xlim(0, 1.03)
    ax_b.set_xlabel("SCR-DTI score")
    ax_b.grid(axis="x", color="#E4E7E6", linewidth=0.5)
    ax_b.set_title("Representative ranked pairs", loc="left", fontsize=8, fontweight="bold")

    ax_c.axis("off")
    table_frame = evidence[["drug", "target_symbol", "role", "external_support"]].copy()
    table_frame["role"] = table_frame["role"].replace(
        {"Established pharmacology": "Established", "Prioritised hypothesis": "Hypothesis"}
    )
    table_frame["external_support"] = table_frame["external_support"].replace(
        {"family-neighborhood": "Family", "direct": "Direct", "pathway": "Pathway"}
    )
    table = ax_c.table(
        cellText=table_frame.values,
        colLabels=["Drug", "Target", "Role", "Support"],
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0, 0.03, 1, 0.91],
        colWidths=[0.36, 0.20, 0.24, 0.20],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(5.6)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#D9DEDC")
        cell.set_linewidth(0.4)
        cell.set_facecolor("white" if row else PALETTE["light"])
        if row == 0:
            cell.set_text_props(weight="bold")
    ax_c.set_title("Evidence annotation", loc="left", fontsize=8, fontweight="bold", pad=4)

    for label, axis in zip(("a", "b", "c"), (ax_a, ax_b, ax_c)):
        axis.text(
            -0.04,
            1.04,
            label,
            transform=axis.transAxes,
            fontsize=9,
            fontweight="bold",
            va="top",
        )

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    stem = figures / "figure5_ad_candidate_prioritization_corrected"
    outputs = {
        "svg": stem.with_suffix(".svg"),
        "pdf": stem.with_suffix(".pdf"),
        "tiff": stem.with_suffix(".tiff"),
        "png": stem.with_suffix(".png"),
    }
    fig.savefig(outputs["svg"], bbox_inches="tight")
    fig.savefig(outputs["pdf"], bbox_inches="tight")
    fig.savefig(outputs["tiff"], dpi=600, bbox_inches="tight")
    fig.savefig(outputs["png"], dpi=200, bbox_inches="tight")
    plt.close(fig)
    return outputs


def build(output_dir: Path) -> dict[str, Any]:
    sources = build_source_data(output_dir)
    figures = render_figure(sources, output_dir)
    score_frame = pd.read_csv(sources["scores"])
    gate_checks = {
        "pair_count_120": bool(len(score_frame) == 120),
        "drug_count_10": bool(score_frame["drug"].nunique() == 10),
        "target_count_12": bool(score_frame["target_symbol"].nunique() == 12),
        "unique_pairs": bool(not score_frame.duplicated(["molecule_id", "protein_id"]).any()),
        "finite_scores": bool(np.isfinite(score_frame["scrdti_score"]).all()),
        "scores_in_unit_interval": bool(score_frame["scrdti_score"].between(0, 1).all()),
        "all_source_data_resolved": all(path.is_file() for path in sources.values()),
        "all_figure_exports_resolved": all(path.is_file() for path in figures.values()),
    }
    report = {
        "schema": "scrdti_ad_figure5_corrected_v1",
        "figure_contract": {
            "core_conclusion": (
                "The exact-load SCR-DTI model produces an interpretable AD-centred "
                "ranking that recovers established pharmacology and nominates explicit hypotheses."
            ),
            "evidence_chain": {
                "panel_a": "complete 10 x 12 corrected score matrix",
                "panel_b": "representative established and hypothesis pairs",
                "panel_c": "pair-level external evidence categories",
            },
            "archetype": "quantitative grid",
            "backend": "python_matplotlib",
            "claim_limit": (
                "illustrative prioritisation; not translational or biochemical validation"
            ),
        },
        "checks": gate_checks,
        "source_data": {key: artifact(path) for key, path in sources.items()},
        "figures": {key: artifact(path) for key, path in figures.items()},
        "decision": "PASS" if all(gate_checks.values()) else "STOP",
    }
    (output_dir / "gate_decision.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = build(args.output_dir.resolve(strict=False))
    print(json.dumps({"decision": report["decision"], "checks": report["checks"]}, indent=2))


if __name__ == "__main__":
    main()
