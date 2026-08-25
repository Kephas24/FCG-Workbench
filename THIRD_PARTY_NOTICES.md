# Third-party notices and citations

FCG Workbench is an original workflow and user interface built on established
open-source neuroimaging methods. It is not a new gradient-embedding algorithm.

## Runtime dependencies

- **BrainSpace** is used for affinity construction and diffusion-map gradient
  embedding. BrainSpace is distributed under the BSD 3-Clause License. Cite:
  Vos de Wael R, Benkarim O, Paquola C, et al. *BrainSpace: a toolbox for the
  analysis of macroscale gradients in neuroimaging and connectomics datasets.*
  Communications Biology. 2020;3:103. https://doi.org/10.1038/s42003-020-0794-7
- Other runtime dependencies are listed with pinned direct versions in
  `requirements-fcg.txt`. They are installed by the user; their licenses remain
  their respective authors' licenses.

## Bundled Schaefer resources

The `resources/atlas/Schaefer200_17Networks` and
`resources/atlas/Schaefer400_17Networks` folders contain source-derived
Schaefer-2018 resources and local integrity manifests. The original resources
come from the CBIG repository, which is released under the MIT License:
https://github.com/ThomasYeoLab/CBIG

Please cite: Schaefer A, Kong R, Gordon EM, et al. Local-global parcellation
of the human cerebral cortex from intrinsic functional connectivity MRI.
*Cerebral Cortex.* 2018;28:3095-3114. https://doi.org/10.1093/cercor/bhx179

The bundled 3-mm FSLMNI152 label images were generated from the corresponding
official 1-mm label images using nearest-neighbour resampling for the GRETNA
grid described in each bundled README. Their provenance is recorded by SHA-256
in the corresponding manifest.

## Deliberately omitted resources

This source release does **not** bundle AAL90 tables, BrainNet Viewer surface
files, Python runtimes, package caches, executable installers, participant
data, analysis outputs, or copies of papers. Users who need optional AAL or
BrainNet-compatible assets must obtain them from their original distributors
and comply with their licences and citation requirements.
