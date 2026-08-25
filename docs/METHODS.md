# Methods and scope

## Scope

FCG Workbench accepts precomputed, square FC matrices with a known ROI order.
It does not preprocess BOLD data or estimate functional connectivity from raw
time series. Users must document preprocessing, nuisance regression, temporal
filtering, motion exclusion, FC estimation, and atlas extraction separately.

## Gradient workflow

1. Step 01 verifies metadata-to-matrix matching, dimensions, finite values,
   matrix symmetry, correlation-range assumptions, atlas checksums, and matrix
   ROI ordering.
2. Step 02 makes a common reference. For Fisher-z input, it averages in
   Fisher-z space and converts the pooled result back to correlation space.
3. Step 03 applies row-wise sparsity, normalized-angle affinity, and
   diffusion-map embedding (approach = dm, alpha = 0.5, diffusion_time = 0).
   The default removes the weakest 90% of each row.
4. Step 04 calculates each participant's gradients with the same settings and
   Procrustes-aligns them to the reference. Alignment correlations and
   distances are retained as QC information.
5. Steps 05–08 use a predeclared, QC-passed subset of G1–G3. The scree curve is
   retained for stability QC; it must not be used to select statistical outcomes
   after viewing group results.

## Statistics

Subject-level outcomes are analysed with a covariate-adjusted OLS model using
HC3 robust covariance. Omnibus group tests and pairwise contrasts are reported
separately, and the configured correction family is written to the results.
Node-level tests treat participants—not nodes—as independent observations.
By default, each selected gradient has an omnibus ROI family controlled by
Benjamini-Hochberg FDR; pairwise comparisons are gated by positive omnibus
findings and protected with Holm correction.

Freedman-Lane permutation analysis is optional sensitivity analysis. It is not
a substitute for a design appropriate to clustered, familial, repeated-measure,
or multilevel data. Such designs require a suitable mixed model or a
multi-level exchangeability method (for example, PALM-style blocks).

## Interpretation limits

- Gradient sign is arbitrary unless an orientation rule or external anchor is
  declared in advance.
- Gradient ranges and dispersions are comparable only within the same atlas,
  affinity kernel, sparsity, embedding, and alignment framework.
- A pooled reference may be dominated by the numerically larger group. Choose
  pooled, healthy-control, or independent-reference templates before analysis.
- FCG Workbench does not make a result valid by itself. Validate the workflow
  with independent data and report all analytical decisions.

## Core references

- Vos de Wael R, et al. BrainSpace: a toolbox for the analysis of macroscale
  gradients in neuroimaging and connectomics datasets. *Communications
  Biology.* 2020;3:103. https://doi.org/10.1038/s42003-020-0794-7
- Margulies DS, et al. Situating the default-mode network along a principal
  gradient of macroscale cortical organization. *PNAS.* 2016;113:12574-12579.
  https://doi.org/10.1073/pnas.1608282113
- Schaefer A, et al. Local-global parcellation of the human cerebral cortex
  from intrinsic functional connectivity MRI. *Cerebral Cortex.*
  2018;28:3095-3114. https://doi.org/10.1093/cercor/bhx179
