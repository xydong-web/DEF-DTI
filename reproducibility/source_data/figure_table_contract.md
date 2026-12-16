# SCR-DTI main display contract v1

Target journal: Journal of Cheminformatics research article. Backend:
Python/matplotlib only. Main-display target: one Methods figure, four Results
figures, and three Results tables.

## Figure 4 contract (READY)

- Core conclusion: Fold-specific removal of direct held-out DTI edges leaves
  stable Hetionet discrimination and early enrichment, while validation-only
  temperature scaling improves probability quality.
- Archetype: four-panel quantitative validation composite; integrity checks
  are reported in the legend, Table 3, and source data rather than the plot area.
- Final size: 183 mm double-column width; editable SVG/PDF plus 600-dpi TIFF
  and 300-dpi PNG preview.
- Panel a: Five-fold precision-recall profiles, pooled profile, prevalence
  reference, and pooled AUROC/AUPRC summary.
- Panel b: Continuous early enrichment from 0.1% to 10% screening depth, with
  the registered EF@1%, EF@5%, and EF@10% estimates marked explicitly.
- Panel c: pooled raw/calibrated reliability, faint fold-level traces, perfect
  calibration reference, and log-scaled probability-bin counts.
- Panel d: fold-level Brier, ECE, and NLL error reductions on a common scale,
  with fold means, bootstrap 95% intervals, absolute fold-mean values, and any
  adverse fold retained explicitly.
- Statistics: folds (n = 5) are the independent units; fold-bootstrap 95%
  intervals and 1,000 label permutations are reported in source data; the five
  registered ranking tests use Holm correction.
- Reviewer risk: fold-specific temperatures preserve within-fold ordering but
  can alter pooled ordering across folds; the caption states this explicitly.

## Supplementary relocation

- Figure S1: complete ablations, after row-level provenance closure.
- Figure S2: confidence-margin and graph-coverage slices; use
  `confidence-margin`, not `uncertainty`.
- Figure S3: bidirectional zero-shot retrieval.
- Figure S4: per-fold reliability curves.
- Figure S5: complete AD score matrix and annotations, after lineage reconciliation.
- Figure S6: residue attribution and co-crystal examples, explicitly exploratory.
- Tables S1-S11: dataset/split metadata, per-seed/per-fold results, ablations,
  integrity checks, candidate records, and attribution cases as listed in the
  manuscript display plan.
