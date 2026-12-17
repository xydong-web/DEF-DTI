# DEF-DTI Architecture

**DEF-DTI** (*Decision-Level Evidence Factorization for Drug–Target Interaction
Prediction Across Data Regimes*) separates heterogeneous biomedical evidence
into three explicit decision stages rather than mixing them into one joint
feature bottleneck:

## Stage 1 — Pair-Level Semantic Evidence (`src/defdti/model.py`, `src/defdti/defdti_pair.py`)

- Offline pooled embeddings from **MoLFormer**, **MolT5**, and **ESM-2** are
  projected into a shared normalized space (`_projection_mlp`, L2-normalized).
- `HierarchicalCrossAttention` (HCA) conditions the molecular views on the
  protein representation and forms a fused pair token over active modality
  tokens (manuscript Eqs. 6–8).
- The frozen pair-level logit sums the direct molecule–protein head
  (`PairSemanticHead`, `f_main`) and the HCA pair-token head (`hca_logit_head`,
  `f_pair`, Eq. 9). Across folds, `z` is averaged over training seeds 42, 43,
  and 44 via `load_pair_predictor` (`use_graph_context=False`,
  `use_kge_refinement=False`).

## Stage 2 — Training-Label Neighborhood Support (`src/defdti/defdti.py`)

- Complementary relational support is derived strictly from training-split
  labels without leaking validation or test edges:
  - Across the six non-Hetionet benchmarks: a 7-feature label-neighborhood
    histogram gradient-boosting head (`EH2-G`) combined with `z`.
  - On Hetionet: a 16-channel relational support vector (`g0..g15`, warm-start)
    or `eh` tree logit (compound-/target-disjoint), combined with `z` via a
    validation-fitted `C=0.5` standardized logistic combiner (`fit_base`).

## Stage 3 — Coverage-Masked Additive Linear KGE Residual & Calibration (`src/defdti/defdti.py`, `src/defdti/calibration.py`)

- For pairs whose compound and protein endpoints both map to the direct-edge-removed
  knowledge graph (OptimusKG V3.2, excluding direct and inverse compound–protein
  edges), a validation-fitted linear residual `r = m_kge * (w * s_std + b)` is
  added to the fixed Stage 2 base logit (`fit_hetionet_residual`, `predict`;
  disabled in Hetionet target-disjoint mode per pre-registered coverage gating).
- Post-hoc temperature scaling (`fit_temperature`, `apply_temperature`) fits a
  single scalar temperature `T_cal` on the validation split to calibrate final
  probabilities without altering ranking order.

## Historical Checkpoint Compatibility (`src/defdti/compat/`)

For reproducibility with earlier development checkpoints, optional Round-1
neural heads (`GraphContextSupport`, `ConfidenceMarginKGERefinement`) and the
legacy key-mapping loader (`load_legacy_checkpoint`) are isolated under
`src/defdti/compat/` (`legacy.py`, `legacy_heads.py`) and disabled in the
published DEF-DTI Stage 1–3 pipeline.
