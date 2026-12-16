from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PathLike = str | Path


def _to_long_main_results(frame: pd.DataFrame) -> pd.DataFrame:
    if {"metric", "paper_value", "ours_value", "delta", "verdict"} <= set(frame.columns):
        return frame.copy()

    rows: list[dict[str, object]] = []
    metric_specs = [
        ("auprc", "paper_auprc", "ours_auprc", "delta_auprc", "verdict_auprc"),
        ("auroc", "paper_auroc", "ours_auroc", "delta_auroc", "verdict_auroc"),
        ("f1", "paper_f1", "ours_f1", "delta_f1", "verdict_f1"),
        ("accuracy", "paper_accuracy", "ours_accuracy", "delta_accuracy", "verdict_accuracy"),
        ("sensitivity", "paper_sensitivity", "ours_sensitivity", "delta_sensitivity", "verdict_sensitivity"),
    ]
    for row in frame.itertuples(index=False):
        for metric, paper_col, ours_col, delta_col, verdict_col in metric_specs:
            if paper_col in frame.columns and ours_col in frame.columns:
                paper_value = getattr(row, paper_col, None)
                ours_value = getattr(row, ours_col, None)
                if pd.isna(paper_value) or pd.isna(ours_value):
                    continue
                rows.append(
                    {
                        "paper_name": getattr(row, "paper_name", None),
                        "tier": getattr(row, "tier", None),
                        "experiment_id": getattr(row, "experiment_id", None),
                        "dataset": getattr(row, "dataset", None),
                        "split_name": getattr(row, "split_name", None),
                        "metric": metric,
                        "paper_value": paper_value,
                        "ours_value": ours_value,
                        "delta": getattr(row, delta_col, None),
                        "verdict": getattr(row, verdict_col, None),
                        "reference_label": getattr(row, "reference_label", None),
                    }
                )
    return pd.DataFrame(rows)


def build_tables(comparison_csv: PathLike, output_dir: PathLike) -> dict[str, Path]:
    frame = pd.read_csv(comparison_csv)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    main_results_frame = _to_long_main_results(frame)
    main_results = output_root / "main_results.csv"
    main_results_frame.to_csv(main_results, index=False)

    summary_frame = (
        main_results_frame.groupby(["paper_name", "metric", "verdict"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["paper_name", "metric", "verdict"])
        .reset_index(drop=True)
    )
    verdict_summary = output_root / "verdict_summary.csv"
    summary_frame.to_csv(verdict_summary, index=False)

    return {"main_results": main_results, "verdict_summary": verdict_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final paper-style reproduction tables.")
    parser.add_argument("--comparison-csv", required=True, help="Joined comparison CSV with verdicts.")
    parser.add_argument("--output-dir", required=True, help="Directory for final paper-style tables.")
    args = parser.parse_args()

    outputs = build_tables(comparison_csv=args.comparison_csv, output_dir=args.output_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
