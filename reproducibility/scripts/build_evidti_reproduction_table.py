from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def build_table(contract_csv: PathLike, run_roots: dict[str, PathLike], output_csv: PathLike) -> pd.DataFrame:
    contract = pd.read_csv(contract_csv)
    rows: list[dict[str, object]] = []

    for row in contract.itertuples(index=False):
        summary_path = Path(run_roots[row.experiment_id]) / "multitask_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        test_metrics = summary.get("test_metrics", {})
        paper_auprc = float(row.paper_auprc)
        paper_auroc = float(row.paper_auroc)
        ours_auprc = float(test_metrics.get("binary_auprc"))
        ours_auroc = float(test_metrics.get("binary_auroc"))
        delta_auprc = ours_auprc - paper_auprc
        delta_auroc = ours_auroc - paper_auroc
        rows.append(
            {
                "paper_name": getattr(row, "paper_name", "EviDTI"),
                "tier": getattr(row, "tier", "tier1_main"),
                "experiment_id": row.experiment_id,
                "dataset": row.dataset,
                "split_name": row.split_name,
                "primary_metric": getattr(row, "primary_metric", "auprc"),
                "reference_label": getattr(row, "reference_label", ""),
                "paper_auprc": paper_auprc,
                "paper_auroc": paper_auroc,
                "ours_auprc": ours_auprc,
                "ours_auroc": ours_auroc,
                "delta_auprc": delta_auprc,
                "delta_auroc": delta_auroc,
                "verdict_auprc": classify_metric_delta("auprc", delta_auprc),
                "verdict_auroc": classify_metric_delta("auroc", delta_auroc),
                "primary_paper_value": paper_auprc if getattr(row, "primary_metric", "auprc") == "auprc" else paper_auroc,
                "primary_ours_value": ours_auprc if getattr(row, "primary_metric", "auprc") == "auprc" else ours_auroc,
                "primary_delta": delta_auprc if getattr(row, "primary_metric", "auprc") == "auprc" else delta_auroc,
                "primary_verdict": classify_metric_delta(
                    getattr(row, "primary_metric", "auprc"),
                    delta_auprc if getattr(row, "primary_metric", "auprc") == "auprc" else delta_auroc,
                ),
            }
        )

    frame = pd.DataFrame(rows)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EviDTI reproduction comparison table.")
    parser.add_argument("--contract-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    build_table(contract_csv=args.contract_csv, run_roots={}, output_csv=args.output_csv)


if __name__ == "__main__":
    main()
