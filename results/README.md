# Hetionet Table 5

`hetionet_table5_folds.csv` contains the fold-level test AUPRC and AUROC of
the final DEF-DTI predictions in the OptimusKG V3.2 revision. It includes ten
folds per regime. The source is the revision's `metrics_per_fold.csv` with
`arm=F`, the arm evaluated on `FINAL`. The public regime names correspond to
`warm_start`, `drug_coldstart`, and `protein_coldstart` in that artifact.
No pair identifiers, features, predictions, or comparator arms are included.

Source `metrics_per_fold.csv` SHA-256:
`a73bf8358ab451bc8c3d14fa7c7cdfe4b55779071b2fe4dab27d51ecdbe54aed`.
With the separate revision archive (`fits/`, `scores/`, and the source CSV),
`python scripts/verify_hetionet.py path/to/archive` refits the decision stage,
checks all 30 sets of final logits, and recomputes the test metrics.

| Regime | AUPRC (SD) | AUROC (SD) |
| --- | ---: | ---: |
| Warm-start | 0.842 (0.006) | 0.977 (0.001) |
| Compound-disjoint | 0.620 (0.036) | 0.897 (0.023) |
| Target-disjoint | 0.686 (0.020) | 0.938 (0.006) |

Run `defdti summarize-hetionet --fold-metrics results/hetionet_table5_folds.csv`
to generate unrounded statistics.

## Prediction Score Archives (GitHub Release `v1.0`) and Audit Summaries

- **Prediction score files (`scores/*.parquet`, 63 files, 123.77 MB)**: Download `DEF-DTI_Prediction_Scores_Release_v1.0.zip` from the repository's [Releases (`v1.0`)](https://github.com/xydong-web/DEF-DTI/releases/tag/v1.0) page, extract `scores/*.parquet` into `results/scores/`, and verify integrity via `sha256sum -c SCORES_SHA256SUMS.txt` (`SHA-256 = e41d4f614f4925184b5a26ca3cd62452ed1ce7dfc114651e36d3e0434b24ad7a`).
- **Supporting audit summaries (`../audit_results/`)**: Verified JSON outputs and `SHA256SUMS.txt` underlying Supporting Table S2 Panel B and Supporting Tables S27–S32 (`audit_scripts/`).
- **Preregistered analysis rules (`../analysis_rules/`)**: Immutable rule JSONs, SHA-256 digests, and hash-bound chain files fixing evaluation protocols prior to test scoring.
- **Table and figure reproduction (`../reproducibility/`)**: Scripts and registered source CSVs mapping every Main Table (1–7), Main Figure (1–7), and Supporting Table (S1–S32) in [`reproducibility/REPRODUCE_TABLES_FIGURES.md`](../reproducibility/REPRODUCE_TABLES_FIGURES.md).
