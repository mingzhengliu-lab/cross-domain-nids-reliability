#!/usr/bin/env python3
"""Command-line entry point for cross-domain NIDS reliability experiments and analysis.

Verification, summary tables, and empirical figures run directly from the
archived records in RESULTS_PAPER/ using requirements-analysis.txt (no GPU or
raw traffic needed). Full experiment reruns write to RESULTS/reruns/ and never
overwrite RESULTS_PAPER/.

Command groups
--------------
  Verification & presentation:
    verify              Verify archived experiment grids, seed means, and split isolation
    figures             Render empirical Figures 2-8 (PDF, SVG, and plotted-value CSVs)
    tables              Export summary tables (CSV and LaTeX) from archived results
    summarize           Summarize newly generated rerun outputs
    collect-results     Collect rerun inputs for the seven empirical figures and nine summary tables

  Data preparation:
    prepare-data        Reconstruct or verify processed NFv2 arrays from raw Parquet files
    verify-data         Audit exact-duplicate groups and cross-benchmark feature overlap

  Core experiments:
    matrix              Run multi-domain experiment grids (stage3, anomaly, adaptation, ...)
    stage3              Run a single leave-one-domain-out DG source model cell
    stage3-summary      Aggregate 28-cell DG main matrix outputs
    tabular             Run supervised tabular baselines (LogReg, HistGB, ExtraTrees, LightGBM)
    anomaly             Run source-benign anomaly detectors
    domain-fingerprint  Run domain-identifiability experiments
    domain-summary      Aggregate domain-fingerprint outputs
    label-conflict      Run conditional label-shift diagnostics
    label-summary       Aggregate conditional label-shift outputs
    qtransport          Run unlabeled marginal quantile alignment (Q-TRANSPORT)
    matched-control     Run matched native feature-space controls
    q-summary           Summarize paired nine-seed Q-TRANSPORT comparisons
    q-check             Check Q-TRANSPORT rerun parity against archived records
    staircase           Run matched-support S0-S3 target information staircase
    adaptation          Run target fine-tuning (Full-FT and Target-only) for N >= 50
    low-budget          Run low-budget adaptation confirmation (N = 10, 20)
    deployment-summary  Aggregate 732-run deployment operating-point evaluations

  Sensitivity & ablations:
    support-controls        Passive support-sampling and alternative ToN split controls
    target-calibration      Disjoint target benign-calibration evaluations (+100 / +500 EDGs)
    threshold-sensitivity   Threshold-policy and multiplicity-reweighting sensitivity
    extended-controls       Fixed-test RQ1, single-factor Q-Source-CDF, and hidden-layer probes
    probe-controls          12-seed Q-TRANSPORT, prevalence sweeps, and 84-checkpoint probes
    shift-diagnostics       Feature-level KS/SMD, coarsened clusters, and consistent-schedule FT
    calibration-controls    Low-FPR ROC bootstrap CIs, DomainBed HPO, and source-cutoff controls
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
Q_SEEDS = "1,7,42,99,1234,2026,2027,2028,55555"
RERUNS = ROOT / "RESULTS/reruns"

COMMANDS = {
    # Verification & presentation
    "verify": ("CODE/analysis/audit_results.py", []),
    "audit": ("CODE/analysis/audit_results.py", []),
    "figures": ("CODE/figures/plot_empirical_figures.py", []),
    "tables": ("CODE/analysis/derive_paper_tables.py", []),
    "summarize": ("CODE/analysis/summarize_reruns.py", []),
    "collect-results": ("CODE/analysis/collect_reruns.py", []),
    # Data preparation
    "prepare-data": ("CODE/prepare_data.py", []),
    "verify-data": ("CODE/analysis/verify_data.py", []),
    # Core experiments
    "matrix": ("CODE/run_matrix.py", []),
    "stage3": ("CODE/experiment_stage3/stage3_run.py", ["--output_root", str(RERUNS / "stage3")]),
    "stage3-summary": ("CODE/experiment_stage3/stage3_aggregate.py", ["--stage3_dir", str(RERUNS / "stage3"), "--output_dir", str(RERUNS / "stage3_summary")]),
    "tabular": ("CODE/experiment_diagnostics/run_tabular_baselines.py", ["--out_dir", str(RERUNS / "tabular_baselines"), "--aggregate_dir", str(RERUNS / "tabular_aggregate")]),
    "anomaly": ("CODE/experiment_diagnostics/run_anomaly_benchmark.py", ["--output_root", str(RERUNS / "anomaly")]),
    "domain-fingerprint": ("CODE/experiment_diagnostics/run_nfv2_domain_fingerprint_relational_v1.py", ["--output-root", str(RERUNS / "domain_fingerprint")]),
    "domain-summary": ("CODE/experiment_diagnostics/aggregate_nfv2_domain_fingerprint_relational_v1.py", ["--root", str(RERUNS / "domain_fingerprint")]),
    "label-conflict": ("CODE/experiment_diagnostics/run_nfv2_conditional_label_shift_audit_v1.py", ["--output_dir", str(RERUNS / "label_conflict"), "--model_root", str(RERUNS / "domain_fingerprint")]),
    "label-summary": ("CODE/experiment_diagnostics/aggregate_nfv2_conditional_label_shift_audit_v1.py", ["--root", str(RERUNS / "label_conflict"), "--domain-root", str(RERUNS / "domain_fingerprint")]),
    "qtransport": ("CODE/experiment_low_label/run_qtransport_fair_cpu_v2.py", ["--seeds", Q_SEEDS, "--max-rows", "25000", "--output", str(RERUNS / "qtransport")]),
    "matched-control": ("CODE/experiment_low_label/run_matched_expert_control.py", ["--source-seeds", Q_SEEDS, "--max-rows", "25000", "--output", str(RERUNS / "matched_control")]),
    "q-summary": ("CODE/experiment_low_label/derive_rq3_seed_basis_9.py", ["--output", str(RERUNS / "q_summary")]),
    "q-check": ("CODE/experiment_low_label/check_qtransport_reproduction.py", []),
    "staircase": ("CODE/experiment_staircase/run_s0_s3_staircase.py", ["--out", str(RERUNS / "staircase"), "--score-root", str(RERUNS / "stage3")]),
    "adaptation": ("CODE/experiment_low_label/run_finetune_from_checkpoint.py", ["--output_root", str(RERUNS / "adaptation")]),
    "low-budget": ("CODE/experiment_low_label/run_nfv2_target_label_budget_confirmation_v1.py", ["--output-root", str(RERUNS / "low_budget"), "--stage3-root", str(RERUNS / "stage3")]),
    "deployment-summary": ("CODE/experiment_low_label/aggregate_nfv2_target_label_budget_confirmation_v1.py", ["--output-root", str(RERUNS / "deployment_summary")]),
    # Sensitivity & ablations
    "support-controls": ("CODE/experiment_sensitivity/run_support_controls.py", []),
    "target-calibration": ("CODE/experiment_sensitivity/run_target_calibration.py", []),
    "threshold-sensitivity": ("CODE/analysis/derive_threshold_sensitivity.py", []),
    "extended-controls": ("CODE/analysis/derive_extended_controls.py", []),
    "probe-controls": ("CODE/analysis/derive_probe_and_prevalence_controls.py", []),
    "shift-diagnostics": ("CODE/analysis/derive_shift_and_cluster_diagnostics.py", []),
    "calibration-controls": ("CODE/analysis/derive_calibration_and_hpo_controls.py", []),
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=COMMANDS, metavar="COMMAND")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script, defaults = COMMANDS[args.command]
    extra = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    command = [sys.executable, str(ROOT / script), *defaults, *[s for s in extra if s != "--print-command"]]
    if "--print-command" in extra:
        import shlex
        print(shlex.join(command))
        return 0
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
