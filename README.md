# FCG Workbench

**FCG Workbench** is a local, reproducible research workflow for functional
connectivity gradient (FCG) analysis from precomputed region-by-region
functional-connectivity matrices. It provides input quality control, reference
construction, diffusion-map gradients, individual Procrustes alignment,
subject-level and node-level statistics, anatomical annotation, and
publication-oriented figures.

> Research use only. This software is not a clinical or diagnostic device, and
> all statistical and biological conclusions require researcher review.

## What it does

1. Validates participant metadata, FC-matrix dimensions, symmetry, finite
   values, atlas provenance, and ROI ordering.
2. Constructs a pooled reference FC matrix (Fisher-z averaging when applicable).
3. Computes normalized-angle diffusion-map gradients with BrainSpace.
4. Aligns individual gradients to the reference using Procrustes rotation.
5. Summarizes gradient ranges and dispersion.
6. Runs covariate-adjusted HC3-robust GLM statistics with explicit multiple
   comparison control.
7. Generates CSV tables, PDF figures, and lossless TIFF figures.

See [the methods note](docs/METHODS.md) for the exact workflow and its limits.

## Installation

Requires 64-bit Python 3.12 on Windows, macOS, or Linux. From the repository
root:

    python -m venv .venv
    .\.venv\Scripts\python -m pip install --upgrade pip
    .\.venv\Scripts\python -m pip install -r requirements-fcg.txt
    .\.venv\Scripts\python fcg_web.py

Then open http://127.0.0.1:8765. On Windows, start_fcg_web.bat starts the
already-created virtual environment. Keep the app on the local machine; it is
not designed for network deployment.

## Quick start

1. Copy fcg_config.toml to a project-specific location outside this Git
   checkout, then edit the data, output, metadata, and matrix paths.
2. Place a participants.csv file and FC matrices in the structure described by
   that configuration.
3. Start the web app, select the configuration, run step 01, and resolve every
   QC error before running steps 02–08.
4. Fix the reference template, atlas, parameters, analysis gradients, and
   multiple-comparison plan before inspecting group-level results.

The included default configuration is intentionally generic and contains no
participant data, result paths, or personal absolute paths. Schaefer-200 is the
default preset; Schaefer-400 is also bundled. Use **Custom** for other atlases.

## Testing

    .\.venv\Scripts\python -m unittest discover -s tests -v

The tests are synthetic and validate core configuration, component-selection,
design-matrix, and robust-statistics behavior. They do not replace validation
on an independently curated neuroimaging dataset.

## Citation and licensing

- Cite this software using [CITATION.cff](CITATION.cff).
- The original FCG Workbench source code is released under the MIT License.
- Retain the notices and citations in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) when reusing the bundled
  Schaefer resources or the underlying methods.

## Development disclosure

This researcher-directed software was developed with generative-AI assistance
for programming. The maintainer is responsible for the research question,
methodological choices, implementation review, validation, and interpretation
of results.

## 中文说明

FCG Workbench 是面向已计算 ROI×ROI 功能连接矩阵的本地 FCG 研究流程。它不
替代影像预处理，也不构成临床诊断软件。请在正式统计前固定图谱、参考模板、
梯度、协变量与多重校正方案，并对所有结果进行研究者复核。

如用于论文，请说明该工作台建立在 BrainSpace 和既有 FCG 方法基础上；不要将其
表述为新提出的 FCG 数学算法。关于输入、方法与局限见 docs/METHODS.md。
