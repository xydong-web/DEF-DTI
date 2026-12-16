# Reproducing Manuscript Tables, Figures, and Supporting Audits

This guide maps every Main Table (1–7), Main Figure (1–7), and Supporting Information table (S1–S32) to its corresponding script and input data.

## Prerequisites
1. Install the DEF-DTI package from the repository root (`pyproject.toml` / `environment.yml`).
2. Download `DEF-DTI_Prediction_Scores_Release_v1.0.zip` from **GitHub Releases (`v1.0`)** of `https://github.com/xydong-web/DEF-DTI` and extract `scores/*.parquet` into `results/scores/`.
3. Verify score integrity with `sha256sum -c SCORES_SHA256SUMS.txt`.

## Display-Item Mapping
- **Main Tables 1–7 & Supporting Tables S1–S26**: `reproducibility/scripts/build_final_paper_tables.py`, `build_evidti_reproduction_table.py`, `build_gramdti_reproduction_table.py`, `defdti_20261106_build_assets.py`, `defdti_20261106_e2_aggregate.py`.
- **Main Figures 2–7**: `reproducibility/scripts/defdti_20261116_all_optimus_figures.py`, `defdti_20261114_figure3_manuscript.py`, `build_corrected_ad_figure.py`, `defdti_20261114_figure6_render.py`, `render_figure8_residue_attribution_pocket_views.py`.
- **Supporting Table S2 Panel B (held-out test cross-check)**: `audit_scripts/run_table_s2_test_crosscheck.py` -> `audit_results/table_s2_test_crosscheck.json`.
- **Supporting Table S27 (Stage 1 head decomposition)**: `audit_scripts/run_tier2a_head_decomp.py` -> `audit_results/tier2_a_head_decomp.json`.
- **Supporting Table S28 (Stage 2 Tanimoto floor & Stage 3 split-validation calibration)**: `audit_scripts/run_tier1_cpu_audits.py` and `audit_scripts/run_tier1_extras.py` -> `audit_results/tier1_results.json`, `audit_results/tier1_extras.json`.
- **Supporting Table S29 (tautomer & pH 7.4 protonation sensitivity via OpenBabel + monoprotonated biguanide)**: `audit_scripts/run_tier2c_protonation_sens.py` -> `audit_results/tier2_c_protonation_sens.json`.
- **Supporting Tables S30–S31 (continuous affinity stratification, activity cliffs, 1,022-aa truncation)**: `audit_scripts/run_tier1_cpu_audits.py` -> `audit_results/tier1_results.json`.
- **Supporting Table S32 (Figure 7 pair-level aggregation & unrelated-ligand IG negative controls)**: `audit_scripts/run_tier2b_fig7_negctrl.py` -> `audit_results/tier2_b_fig7_negctrl.json`.
- **Preregistered Analysis Rules & Hash Chains**: `analysis_rules/`.
