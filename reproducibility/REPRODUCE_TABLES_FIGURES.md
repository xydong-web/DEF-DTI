# Reproducing DEF-DTI Manuscript Tables, Figures, and Audits

## 1. Prediction Score Archive (GitHub Release `v1.0`)

1. Download `DEF-DTI_Prediction_Scores_Release_v1.0.zip` from
   [GitHub Releases (`v1.0`)](https://github.com/xydong-web/DEF-DTI/releases/tag/v1.0).
2. Extract `scores/*.parquet` into `results/scores/`.
3. Verify file integrity with `sha256sum -c SCORES_SHA256SUMS.txt`.

## 2. Display-Item Mapping

- **Table 5 (Hetionet 10-fold summary)**: `defdti summarize-hetionet --fold-metrics results/hetionet_table5_folds.csv` + Stage 2–3 decision replay via `src/defdti/defdti.py` (`docs/DEF_DTI.md`, or `python scripts/verify_hetionet.py <revision_archive_dir>`).
- **Figure 3 & Supporting Figure S4 (Strict direct-edge-removed Hetionet & calibration)**: Registered source CSVs in `reproducibility/source_data/` (`figure3_*.csv`, `strict_hetionet_integrity.csv`, `supplementary_figure_s4_reliability_by_fold.csv`; see `reproducibility/source_data/SOURCE_DATA_README.md`).
- **Main & Benchmark Comparison Tables**: Standalone table builders in `reproducibility/scripts/`:
  - `reproducibility/scripts/build_final_paper_tables.py`
  - `reproducibility/scripts/build_evidti_reproduction_table.py`
  - `reproducibility/scripts/build_gramdti_reproduction_table.py`
  - `reproducibility/scripts/defdti_20261106_e2_aggregate.py` (Supporting Table S2 Panel A Val-OOF contrast aggregator)
- **Supporting Table S2 Panel B (held-out test cross-check)**: `audit_scripts/run_table_s2_test_crosscheck.py` -> `audit_results/table_s2_test_crosscheck.json`.
- **Supporting Table S27 (Stage 1 head decomposition)**: `audit_scripts/run_tier2a_head_decomp.py` -> `audit_results/tier2_a_head_decomp.json`.
- **Supporting Table S28 (Stage 2 Tanimoto floor & Stage 3 split-validation calibration)**: `audit_scripts/run_tier1_cpu_audits.py` and `audit_scripts/run_tier1_extras.py` -> `audit_results/tier1_results.json`, `audit_results/tier1_extras.json`.
- **Supporting Table S29 (tautomer & physiological pH 7.4 protonation sensitivity via OpenBabel + monoprotonated biguanide)**: `audit_scripts/run_tier2c_protonation_sens.py` -> `audit_results/tier2_c_protonation_sens.json`.
- **Supporting Tables S30–S31 (continuous affinity potency stratification, activity cliffs, 1,022-aa truncation)**: `audit_scripts/run_tier1_cpu_audits.py` -> `audit_results/tier1_results.json`.
- **Supporting Table S32 (Figure 7 pair-level aggregation & unrelated-ligand IG negative controls)**: `audit_scripts/run_tier2b_fig7_negctrl.py` -> `audit_results/tier2_b_fig7_negctrl.json`.
- **Preregistered Analysis Rules & SHA-256 Chains (Supporting Table S9)**: `analysis_rules/`.
