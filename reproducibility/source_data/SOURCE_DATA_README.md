# SCR-DTI figure and table source data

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
