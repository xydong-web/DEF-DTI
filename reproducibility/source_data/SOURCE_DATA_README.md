# DEF-DTI Source Data (Figure 3 / Table 5 & Supporting Figure S4)

This directory contains the exported fold-level and aggregated source tables underlying the strict direct-edge-removed Hetionet evaluation and probability calibration analyses in **DEF-DTI** (*Advanced Science*):

| File | Manuscript Display Mapping |
| --- | --- |
| `strict_hetionet_integrity.csv` | Direct-edge removal and validation/test disjointness integrity checks (Methods §4.3, Table 5) |
| `figure3_registered_discrimination.csv` | **Figure 3a** — Direct-edge-removed fold discrimination metrics |
| `figure3_registered_enrichment.csv` | **Figure 3b** — Early enrichment metrics across folds |
| `figure3_registered_permutation_tests.csv` | **Figure 3a–b** — Paired permutation tests across folds |
| `figure3ab_ranking_profiles.csv` | **Figure 3a–b** — Per-fold ranking curves |
| `figure3c_reliability.csv` | **Figure 3c** — Aggregated reliability diagram bins |
| `figure3c_reliability_by_fold.csv` | **Figure 3c** — Fold-level reliability bins |
| `figure3d_calibration_effect.csv` | **Figure 3d** — Post-hoc validation temperature scaling effect |
| `figure3d_calibration_ratio.csv` | **Figure 3d** — Calibration improvement ratios |
| `figure3d_probability_quality.csv` | **Figure 3d** — Brier score, NLL, and ECE summaries |
| `supplementary_figure_s4_reliability_by_fold.csv` | **Supporting Figure S4** — Fold-by-fold reliability curves |

Full prediction score `.parquet` archives across all 63 benchmark settings/folds are distributed via **GitHub Releases (`v1.0`)** in `DEF-DTI_Prediction_Scores_Release_v1.0.zip`.
