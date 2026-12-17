# DEF-DTI Reproducibility Guide

## What this repository guarantees

This public release provides:

1. **Core DEF-DTI package (`src/defdti/`)**: Installable, data-free Python
   implementation covering Stage 1 pair-level HCA modeling (`model.py`,
   `defdti_pair.py`), Stage 2–3 decision-level combination and coverage-masked
   linear KGE refinement (`defdti.py`, `defdti_cli.py`), post-hoc temperature
   calibration (`calibration.py`), direct-edge removal (`graph_control.py`),
   and historical checkpoint compatibility (`compat/`). Local tests (`pytest`)
   verify all core components and a synthetic CPU workflow without private
   cluster paths or bundled weights.
2. **Preregistered analysis rules (`analysis_rules/`)**: Immutable rule files
   and SHA-256 hash chains documenting pre-registered evaluation decisions
   (Supporting Table S9).
3. **Zero-retraining diagnostic audits (`audit_scripts/`, `audit_results/`)**:
   Scripts and hash-verified JSON outputs (`audit_results/SHA256SUMS.txt`) for
   Supporting Table S2 Panel B and Supporting Tables S27–S32.
4. **Registered source data & Release `v1.0` prediction scores
   (`reproducibility/`, GitHub Releases)**: Clean Figure 3 / Table 5 & Fig. S4
   source CSVs, standalone table scripts, and all 63 fold-level prediction
   score `.parquet` archives in `DEF-DTI_Prediction_Scores_Release_v1.0.zip`
   (hosted via [GitHub Releases `v1.0`](https://github.com/xydong-web/DEF-DTI/releases/tag/v1.0)).

## Quick verification on a clean machine

```bash
pip install -e ".[dev]"
pytest
defdti summarize-hetionet --fold-metrics results/hetionet_table5_folds.csv
```

To replay Table S2 Panel B or Table S27–S32 audits from the published scores,
download `DEF-DTI_Prediction_Scores_Release_v1.0.zip` from Release `v1.0`,
extract `scores/*.parquet` into `results/scores/`, and verify checksums with
`sha256sum -c SCORES_SHA256SUMS.txt`.

## External upstream resources

- Pretrained MoLFormer, MolT5, and ESM-2 weights (downloaded from Hugging Face on demand);
- Upstream benchmark datasets (DrugBank, Davis, KIBA, Yamanishi 08, Activation, Inhibition, Hetionet; see `docs/DATA.md`);
- OptimusKG V3.2 (Harvard Dataverse DOI `10.7910/DVN/IYNGEV`).
