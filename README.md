# From Ranking Collapse to Threshold-Transfer Bottlenecks: Evaluating Cross-Domain Reliability in Network Intrusion Detection

Code, fixed split/calibration indices, and archived experimental records for:

> **From Ranking Collapse to Threshold-Transfer Bottlenecks: Evaluating Cross-Domain Reliability in Network Intrusion Detection**  
> MingZheng Liu, Yiyang Fu, Saru Kumari, and Chien-Ming Chen

## Overview

This repository evaluates cross-benchmark reliability of flow-based network intrusion detection systems (NIDS) across four standardized NetFlow v2 benchmarks (**UNSW**, **CIC**, **BoT**, and **ToN**) under leave-one-domain-out (LODO) evaluation. Rather than relying solely on within-benchmark AUROC or post-adaptation ranking metrics, the evaluation separates **target discrimination validity**—evaluated across both raw flows and exact-duplicate feature groups (EDGs)—from **operational threshold-transfer validity** under strict low-false-positive constraints:

- **Zero-shot ranking collapse (RQ1 & RQ2):** Across 28 multi-source domain generalization (DG) method–target conditions, source-internal row AUROC averages **0.9465**, whereas unseen-target row and EDG AUROCs drop to **0.3349** and **0.3846** (below chance in 20/28 EDG cells). Controls across supervised tabular learners, source-benign anomaly detectors, exact-overlap exclusion, expanded hyperparameter searches, and coarsened behavioral clusters show that ranking failure coincides with compound class-conditional feature shifts.
- **Unlabeled quantile alignment vs. supervised target readout (RQ3):** Across nine paired seeds, unlabeled marginal quantile alignment (`Q-TRANSPORT`) shifts target EDG AUROC relative to `Q-Source-CDF` by `+0.414` on UNSW and `+0.129` on CIC (while trailing zero-target `Per-source Native78` on CIC), yet degrades ordering by `-0.169` on BoT and `-0.117` on ToN. Matched within-checkpoint probing across all 84 Stage-3 models alongside the `S0–S3` staircase shows that frozen 64-D representations retain target linear separability in six of seven DG families when given labeled target examples.
- **Ranking recovery vs. threshold-transfer bottlenecks (RQ4):** Among the **38 of 60** `N >= 50` `Full-FT` seed-sets passing post hoc four-benchmark dual-AUROC screening, **36/38** admit non-operational target-test ROC-oracle operating points achieving `>= 20%` flow recall at `<= 5%` FPR on at least three benchmarks, whereas operational 1% source-FPR threshold re-selection passes only **2/38** sets (`0/38` across all four benchmarks) and flow-weighted fold-wise reuse-free held-out source calibration yields a single borderline pass.

## Repository Structure

```text
├── CODE/
│   ├── run_paper.py                 # Unified CLI entry point
│   ├── prepare_data.py              # Reconstruct/verify processed NFv2 arrays (random_state=42)
│   ├── common/nidsbed/              # Models, DG algorithms, splits, and metrics
│   ├── experiment_stage3/           # RQ1 multi-source LODO DG runners
│   ├── experiment_diagnostics/      # RQ2 model-family, fingerprint, and shift diagnostics
│   ├── experiment_low_label/        # RQ3 Q-TRANSPORT & RQ4 target fine-tuning
│   ├── experiment_staircase/        # RQ3 S0-S3 target information staircase
│   ├── experiment_sensitivity/      # Support-sampling and target-calibration runners
│   ├── figures/                     # Empirical figure generation (Figures 2-8)
│   └── analysis/                    # Result verification, table export, and ablations
├── DATA/nfv2_processed/             # Feature list, row/EDG IDs, and fixed split indices
├── RESULTS_PAPER/                   # SHA256SUMS-verified CSV & JSON experiment records (RQ1-RQ4)
├── requirements-analysis.txt        # Lightweight CPU environment for verification & plotting
├── requirements-qtransport.txt      # CPU environment for Q-TRANSPORT & matched controls
└── requirements-experiments.txt     # PyTorch environment for neural training & diagnostics
```

## Quick Start: Verify Archived Results & Reproduce Figures

Use Python 3.10 or 3.11 for result verification, figures, and summary tables (CPU only; no raw traffic files or PyTorch required):

```bash
python3.11 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
.venv-analysis/bin/python CODE/run_paper.py verify
.venv-analysis/bin/python CODE/run_paper.py figures
.venv-analysis/bin/python CODE/run_paper.py tables
```

On Windows, create the environment with `py -3.11 -m venv .venv-analysis` and invoke `.\.venv-analysis\Scripts\python.exe`.

- `verify` checks all **287 archived files (62 CSVs and 225 JSONs)** against [`RESULTS_PAPER/SHA256SUMS`](RESULTS_PAPER/SHA256SUMS), along with experiment grids, per-seed aggregations, HPO selector parity, split disjointness, and operating-point summaries.
- To keep the Git repository lightweight, raw flow arrays and `.pt` checkpoints are omitted from Git history; for standalone score-level recomputation of all 480 `N >= 50` RQ4 AUROCs, ROC-oracle points, 5,000-resample EDG-block bootstrap intervals, source cutoffs, and target calibrations without retraining, download `rq4_n50_audit_bundle.npz` from **GitHub Releases** and run:
  ```bash
  .venv-analysis/bin/python CODE/run_paper.py verify --rq4-bundle rq4_n50_audit_bundle.npz
  ```
- `figures` renders the seven empirical figures (**Figures 2–8**, written to `RESULTS/reruns/figures/` as PDF, SVG, and plotted-value CSVs; pass `--figures 3` for a single plot or `--png` for raster previews):

| Figure | Output stem | Archived source under `RESULTS_PAPER/` | Summary |
|---|---|---|---|
| Fig. 2 | `fig2_target_group_auroc_heatmap` | `RQ1_source_confidence_transfer/stage3_lodo_main_matrix/` | 7 × 4 LODO target EDG-AUROC heatmap |
| Fig. 3 | `fig3_source_target_contrast` | `RQ1_source_confidence_transfer/stage3_lodo_main_matrix/` | Source-internal vs. unseen-target row AUROC |
| Fig. 4 | `fig4_row_group_estimand` | `RQ1_source_confidence_transfer/stage3_lodo_main_matrix/` | Target row AUROC vs. EDG AUROC across 28 cells |
| Fig. 5 | `fig5_qtransport_paired_deltas` | `RQ3_target_information_recovery/` & `sensitivity/` | Paired 9-seed Q-TRANSPORT group-AUROC deltas |
| Fig. 6 | `fig6_staircase_heatmap` | `RQ3_target_information_recovery/s0_s3_staircase/` | S0–S3 target EDG AUROC across budgets `N = 20, 50, 100` |
| Fig. 7 | `fig7_deployment_operating_points` | `RQ4_ranking_vs_deployment/deployment_operating_audit/` | 52 seed-mean target FPR/TPR points grouped by label budget, with ±1 SE |
| Fig. 8 | `fig8_deployment_all_runs` | `RQ4_ranking_vs_deployment/deployment_operating_audit/` | Runs meeting both operating bounds by budget and all 732 operating points (Appendix) |

- `tables` exports CSV and LaTeX summary tables to `RESULTS/reruns/tables/`.

## Dataset Preparation

Experiments use the four [UQ NetFlow v2 benchmarks](https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets) via **Laurens D'hooge's cleaned Kaggle Parquet releases (Version 2, January 2023)**:

| Benchmark | Kaggle dataset | Required Parquet filename | Versioned link |
|---|---|---|---|
| UNSW | [NF-UNSW-NB15-v2](https://www.kaggle.com/datasets/dhoogla/nfunswnb15v2) | `NF-UNSW-NB15-V2.parquet` | [Version 2](https://www.kaggle.com/api/v1/datasets/download/dhoogla/nfunswnb15v2/NF-UNSW-NB15-V2.parquet?datasetVersionNumber=2) |
| CIC | [NF-CSE-CIC-IDS2018-v2](https://www.kaggle.com/datasets/dhoogla/nfcsecicids2018v2) | `NF-CSE-CIC-IDS2018-V2.parquet` | [Version 2](https://www.kaggle.com/api/v1/datasets/download/dhoogla/nfcsecicids2018v2/NF-CSE-CIC-IDS2018-V2.parquet?datasetVersionNumber=2) |
| BoT | [NF-BoT-IoT-v2](https://www.kaggle.com/datasets/dhoogla/nfbotiotv2) | `NF-BoT-IoT-V2.parquet` | [Version 2](https://www.kaggle.com/api/v1/datasets/download/dhoogla/nfbotiotv2/NF-BoT-IoT-V2.parquet?datasetVersionNumber=2) |
| ToN | [NF-ToN-IoT-v2](https://www.kaggle.com/datasets/dhoogla/nftoniotv2) | `NF-ToN-IoT-V2.parquet` | [Version 2](https://www.kaggle.com/api/v1/datasets/download/dhoogla/nftoniotv2/NF-ToN-IoT-V2.parquet?datasetVersionNumber=2) |

Under `random_state = 42`, UNSW, CIC, and ToN draw `500,000` `Label`-stratified rows without replacement (`train_test_split`), whereas BoT retains all `129,437` benign flows paired with `129,437` uniformly sampled attack flows (`RandomState(42)`). Place the downloaded Parquet files in `DATA/nfv2_raw/` without sorting or deduplicating rows; `prepare-data` verifies both the raw SHA-256 checksums ([`raw_data_manifest.json`](DATA/nfv2_processed/raw_data_manifest.json)) and the `random_state = 42` `row_id.npy` indices:

```bash
.venv-analysis/bin/python CODE/run_paper.py prepare-data --output DATA/nfv2_processed
.venv-analysis/bin/python CODE/run_paper.py prepare-data --verify
```

## Running Experiments

All runners write to `RESULTS/reruns/` by default (see `python CODE/run_paper.py --help`).

### 1. Q-TRANSPORT and matched feature-space controls (CPU)

Use Python 3.12 or 3.13. Each paired seed draws up to `25,000` training rows without replacement per source benchmark (`75,000` pooled source rows shared across `Q-TRANSPORT` and `Native78` controls), while `B = 129` quantile edges use all supplied fitting rows (including the full unlabeled target training split for inductive `Q-TRANSPORT`):

```bash
python3.12 -m venv .venv-qtransport
.venv-qtransport/bin/python -m pip install -r requirements-qtransport.txt

.venv-qtransport/bin/python CODE/run_paper.py qtransport
.venv-qtransport/bin/python CODE/run_paper.py matched-control
.venv-qtransport/bin/python CODE/run_paper.py extended-controls --only qtransport-controls
.venv-qtransport/bin/python CODE/run_paper.py q-summary --q-input RESULTS/reruns/qtransport/metrics_long.json --control-input RESULTS/reruns/matched_control/metrics.json
```

### 2. Multi-source DG models and RQ2 diagnostics (PyTorch)

```bash
python3.11 -m venv .venv-experiments
.venv-experiments/bin/python -m pip install -r requirements-experiments.txt

# RQ1: 7 DG methods x 4 LODO targets (HPO search + 3 final seeds)
.venv-experiments/bin/python CODE/run_paper.py matrix stage3 --device cuda
.venv-experiments/bin/python CODE/run_paper.py stage3-summary

# RQ2: model-family baselines, domain fingerprinting, and label-conflict diagnostics
.venv-experiments/bin/python CODE/run_paper.py tabular
.venv-experiments/bin/python CODE/run_paper.py matrix anomaly --device cuda
.venv-experiments/bin/python CODE/run_paper.py summarize families
.venv-experiments/bin/python CODE/run_paper.py matrix domain-fingerprint --device cuda
.venv-experiments/bin/python CODE/run_paper.py domain-summary
.venv-experiments/bin/python CODE/run_paper.py label-conflict
.venv-experiments/bin/python CODE/run_paper.py label-summary
.venv-experiments/bin/python CODE/run_paper.py verify-data --output RESULTS/reruns/data_checks
```

### 3. S0–S3 staircase, target adaptation, and sensitivity controls

```bash
.venv-experiments/bin/python CODE/run_paper.py staircase
.venv-experiments/bin/python CODE/run_paper.py summarize staircase
.venv-experiments/bin/python CODE/run_paper.py matrix adaptation --device cuda
.venv-experiments/bin/python CODE/run_paper.py low-budget
.venv-experiments/bin/python CODE/run_paper.py summarize adaptation
.venv-experiments/bin/python CODE/run_paper.py deployment-summary

.venv-experiments/bin/python CODE/run_paper.py support-controls
.venv-experiments/bin/python CODE/run_paper.py matrix passive-neural --device cuda
.venv-experiments/bin/python CODE/run_paper.py summarize passive
.venv-experiments/bin/python CODE/run_paper.py target-calibration

.venv-analysis/bin/python CODE/run_paper.py collect-results
.venv-analysis/bin/python CODE/run_paper.py figures --results-root RESULTS/reruns/paper_results --output-dir RESULTS/reruns/new_figures
.venv-analysis/bin/python CODE/run_paper.py tables --results-root RESULTS/reruns/paper_results --output-dir RESULTS/reruns/new_tables
```

## License and Citation

Source code in this repository is released under the [MIT License](LICENSE). Original NFv2 benchmark datasets remain subject to their upstream terms (CC BY-NC-SA 4.0; please cite the original dataset providers alongside this work). See [`CITATION.cff`](CITATION.cff) for citation metadata.
