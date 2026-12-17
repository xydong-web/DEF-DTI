from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

def classify_metric_delta(metric_name: str, delta: float, tolerance: float = 0.01) -> str:
    """Classify reproduced-minus-published metric delta against a symmetric tolerance."""
    _ = metric_name
    if delta >= tolerance:
        return "above_published"
    if delta <= -tolerance:
        return "below_published"
    return "within_tolerance"

PathLike = str | Path
METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "auroc": ("binary_auroc",),
    "auprc": ("binary_auprc", "binary_aupr"),
    "f1": ("binary_f1",),
    "accuracy": ("binary_accuracy",),
    "sensitivity": ("binary_sensitivity", "binary_recall"),
}


def _read_metric(test_metrics: dict[str, Any], metric_name: str) -> float:
    aliases = METRIC_ALIASES[metric_name]
    for alias in aliases:
        value = test_metrics.get(alias)
        if value is not None:
            return float(value)
    raise KeyError(f"missing {metric_name} metric in summary; tried aliases={aliases}")


def build_table(contract_csv: PathLike, run_roots: dict[str, PathLike], output_csv: PathLike) -> pd.DataFrame:
    contract = pd.read_csv(contract_csv)
    rows: list[dict[str, object]] = []

    for row in contract.itertuples(index=False):
        summary_path = Path(run_roots[row.experiment_id]) / "multitask_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        test_metrics = summary.get("test_metrics", {})
        metric_values: dict[str, float] = {}
        metric_stds: dict[str, float | None] = {}
        for metric_name in METRIC_ALIASES:
            metric_values[f"paper_{metric_name}"] = float(getattr(row, f"paper_{metric_name}"))
            metric_values[f"ours_{metric_name}"] = _read_metric(test_metrics, metric_name)
            metric_values[f"delta_{metric_name}"] = (
                metric_values[f"ours_{metric_name}"] - metric_values[f"paper_{metric_name}"]
            )
            metric_values[f"verdict_{metric_name}"] = classify_metric_delta(
                metric_name,
                metric_values[f"delta_{metric_name}"],
            )
            std_value = getattr(row, f"paper_{metric_name}_std", None)
            metric_stds[f"paper_{metric_name}_std"] = None if std_value is None or pd.isna(std_value) else float(std_value)

        primary_metric = getattr(row, "primary_metric", "auprc")
        rows.append(
            {
                "paper_name": getattr(row, "paper_name", "GRAM-DTI"),
                "tier": getattr(row, "tier", "tier1_main"),
                "experiment_id": row.experiment_id,
                "dataset": row.dataset,
                "split_name": row.split_name,
                "task_type": getattr(row, "task_type", None),
                "num_folds": getattr(row, "num_folds", None),
                "reference_label": getattr(row, "reference_label", ""),
                "source_table": getattr(row, "source_table", None),
                "source_line_ref": getattr(row, "source_line_ref", None),
                "source_split_label": getattr(row, "source_split_label", None),
                "source_url": getattr(row, "source_url", None),
                "primary_metric": primary_metric,
                **metric_values,
                **metric_stds,
                "primary_paper_value": metric_values[f"paper_{primary_metric}"],
                "primary_ours_value": metric_values[f"ours_{primary_metric}"],
                "primary_delta": metric_values[f"delta_{primary_metric}"],
                "primary_verdict": metric_values[f"verdict_{primary_metric}"],
            }
        )

    frame = pd.DataFrame(rows)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GRAM-DTI reproduction comparison table.")
    parser.add_argument("--contract-csv", required=True)
    parser.add_argument(
        "--run-roots-json",
        required=True,
        help="JSON object mapping experiment_id -> run directory containing multitask_summary.json",
    )
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    run_roots = json.loads(Path(args.run_roots_json).read_text(encoding="utf-8"))
    build_table(contract_csv=args.contract_csv, run_roots=run_roots, output_csv=args.output_csv)


if __name__ == "__main__":
    main()
