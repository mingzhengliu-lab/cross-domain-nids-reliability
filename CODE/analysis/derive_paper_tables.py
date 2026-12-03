"""Export core and sensitivity summary tables (CSV and LaTeX) from archived results.

Reads RESULTS_PAPER/ (or --results-root) and writes summary CSVs and LaTeX
tables to RESULTS/reruns/tables/ without modifying archived inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from CODE.analysis.paper_results import (
    RQ1, RQ2, SENS, STAIR, DEPLOY, DOMAINS, DISPLAY,
    rq1, staircase, deployment, gates, bootstrap_mean, prior_correlations, tabular_raw,
)
from CODE.analysis.output_paths import output_directory
from CODE.analysis import paper_results as results

OUTPUT_ROOT = ROOT / "RESULTS/reruns/tables"
INPUTS = set()
OUTPUTS = []

MODE_LABELS = {"zero_shot": "Zero-shot", "full_ft": "Full-FT", "target_only": "Target-only"}
TEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "_": r"\_",
    "&": r"\&", "#": r"\#", "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
})


def csv(path):
    INPUTS.add(path)
    return pd.read_csv(path)


def latex_text(value):
    text = str(value).translate(TEX_ESCAPES)
    return text.replace(">=", r"\(\geq\)").replace("<=", r"\(\leq\)")


def latex_heading(name):
    # The archived interval column name includes a LaTeX-escaped percent sign.
    parts = [latex_text(line.replace(r"\%", "%")) for line in name.splitlines()]
    return parts[0] if len(parts) == 1 else r"\shortstack{" + r" \\ ".join(parts) + "}"


def export_table(stem: str, caption: str, label: str, columns: str, header: list[str], data_rows: list, compact: bool = False):
    lines = [r"\begin{table}[htbp]", r"\centering\small"]
    if compact:
        lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines += [
        r"\caption{" + latex_text(caption) + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + columns + "}",
        r"\toprule",
        " & ".join(latex_heading(name) for name in header) + r" \\",
        r"\midrule",
    ]
    csv_rows = []
    for r in data_rows:
        if isinstance(r, str):
            lines.append(r)
        else:
            cells = (latex_text(MODE_LABELS.get(value, value)) for value in r)
            lines.append(" & ".join(cells) + r" \\")
            csv_rows.append(r)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = OUTPUT_ROOT / f"{stem}.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUTPUTS.append(tex_path)
    if csv_rows:
        csv_path = OUTPUT_ROOT / f"{stem}.csv"
        pd.DataFrame(csv_rows, columns=[name.replace("\n", " ") for name in header]).to_csv(csv_path, index=False)
        OUTPUTS.append(csv_path)


def main():
    global OUTPUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--results-root", type=Path, default=ROOT / "RESULTS_PAPER")
    args = parser.parse_args()
    results.configure_results(args.results_root)
    globals().update({name: getattr(results, name) for name in ("RQ1", "RQ2", "SENS", "STAIR", "DEPLOY")})
    try:
        OUTPUT_ROOT = output_directory(args.output_dir)
    except ValueError as error:
        parser.error(str(error))

    d = csv(RQ1 / "lodo_main_matrix.csv")
    cache = csv(SENS / "rq1_cache_metrics.csv")
    prior = prior_correlations(csv(SENS / "data_structure.csv"), d)
    prior["inputs"] = [
        dict(path=results.input_path(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in (SENS / "data_structure.csv", RQ1 / "lodo_main_matrix.csv")
    ]
    prior_path = OUTPUT_ROOT / "prior_shift_correlation.json"
    prior_path.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
    OUTPUTS.append(prior_path)

    traditional = RQ2 / "model_family_controls/traditional_supervised"
    raw_path = OUTPUT_ROOT / "tabular_raw.csv"
    tabular_raw(csv(traditional / "tabular_seed_metrics.csv")).to_csv(raw_path, index=False)
    OUTPUTS.append(raw_path)

    # 1. RQ1 source vs. target summary
    rows = []
    for t in DOMAINS:
        z = d[d.target == t]
        c = cache[cache.target == t]
        rows.append([
            DISPLAY[t],
            f"{z.in_auroc_mean.mean():.4f}",
            f"{z.cross_auroc_mean.mean():.4f}",
            f"{c.source_group_auroc.mean():.4f}",
            f"{z.cross_unique_auroc_mean.mean():.4f}",
            f"{z.cross_auprc_mean.mean():.4f}",
        ])
    export_table(
        "rq1_lodo_summary",
        "Source-internal and unseen-target AUROC under row and exact-duplicate-group (EDG) weighting across seven DG methods.",
        "tab:rq1_matched",
        "lrrrrr",
        ["Target", "Source row\nAUROC", "Target row\nAUROC", "Source group\nAUROC", "Target group\nAUROC", "Target row\nAUPRC"],
        rows,
    )

    # 2. Cross-family baselines
    family = csv(RQ2 / "model_family_controls/comparison/baseline_results.csv")
    rows = []
    family_names = {
        "logreg": "LogReg", "histgb": "HistGB", "extratrees": "ExtraTrees", "lightgbm": "LightGBM",
        "mahalanobis": "Mahalanobis", "iforest": "IsolationForest", "autoencoder": "Autoencoder", "deep_svdd": "DeepSVDD",
    }
    for category, title in [("traditional", "Source-supervised classifiers"), ("anomaly", "Source-benign anomaly detectors")]:
        rows.append(r"\multicolumn{7}{l}{\textit{" + title + r"}} \\")
        for method in family.loc[family.category == category, "method"].drop_duplicates():
            z = family[(family.category == category) & (family.method == method)].set_index("target").loc[list(DOMAINS)]
            rows.append([
                family_names[method],
                *[f"{v:.4f}" for v in z.group_auroc_mean],
                f"{z.row_auroc_mean.mean():.4f}",
                f"{z.group_auroc_mean.mean():.4f}",
            ])
        if category == "traditional":
            rows.append(r"\midrule")
    export_table(
        "cross_family_baselines",
        "Model-family controls on retained target records (three-seed domain means and four-domain macro averages).",
        "tab:cross_family_baselines",
        "lrrrrrr",
        ["Method", "UNSW\ngroup", "CIC\ngroup", "BoT\ngroup", "ToN\ngroup", "Row\nmacro", "Group\nmacro"],
        rows,
        compact=True,
    )

    # 3. Cross-benchmark overlap sensitivity
    overlap = csv(SENS / "exact_overlap.csv")
    sensitivity = csv(SENS / "overlap_sensitivity.csv")
    rows = []
    for t in DOMAINS:
        z = overlap[overlap.target == t].iloc[0]
        s = sensitivity[sensitivity.target == t]
        rows.append([
            DISPLAY[t],
            f"{100 * z.test_row_any_match:.3f}",
            f"{100 * z.test_row_opposite_label:.3f}",
            f"{100 * z.test_group_opposite_label:.3f}",
            f"{100 * z.full_row_any_match:.3f}",
            f"{s.excluded_row_auroc.mean():.4f}",
            f"{s.excluded_group_auroc.mean():.4f}",
        ])
    export_table(
        "overlap_sensitivity",
        "Exact feature overlap with source training data (%) and target AUROC after excluding overlapping groups.",
        "tab:overlap_sensitivity",
        "lrrrrrr",
        ["Target", "Test row\noverlap", "Test row\nlabel\nconflict", "Test group\nlabel\nconflict",
         "All-row\noverlap", "Filtered row\nAUROC", "Filtered\ngroup AUROC"],
        rows,
        compact=True,
    )

    # 4. S0-S3 staircase paired increments
    stair = csv(STAIR / "staircase_metrics.csv")
    wide = stair.pivot(index=["target", "n_labeled", "support_seed"], columns="stage", values="auroc_eval_group")
    rng = np.random.default_rng(20260922)
    rows = []
    for high, low in [("S1", "S0"), ("S2", "S1"), ("S3", "S2")]:
        blocks = (wide[high] - wide[low]).groupby("support_seed").mean()
        lo, hi = bootstrap_mean(blocks, rng)
        rows.append([f"{high} - {low}", f"{blocks.mean():+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"])
    export_table(
        "staircase_intervals",
        "Paired S0--S3 group-AUROC increments with support-seed block bootstrap 95% intervals.",
        "tab:staircase_intervals",
        "lrr",
        ["Increment", "Mean", "95\\% seed interval"],
        rows,
    )

    # 5. RQ4 operating-point summary by budget and mode
    dep = csv(DEPLOY / "summary_rows.csv")
    g_summary = gates(dep)
    rows = []
    for r in g_summary.itertuples():
        rows.append([str(r.n_labeled), r.mode, str(r.row_domains), str(r.group_domains), str(r.both_domains), str(r.operating_domains)])
    export_table(
        "rq4_operating_summary",
        "Seed-averaged ranking (AUROC >= 0.70) and transferred 1% source-threshold operating-point (FPR <= 0.05, TPR >= 0.20) domain counts out of 4.",
        "tab:rq4_operating_summary",
        "llrrrr",
        ["Budget\nN", "Mode", "Row AUROC\n>= 0.70", "Group AUROC\n>= 0.70", "Both\n>= 0.70", "Operating\npass"],
        rows,
    )

    # 6. Disjoint target benign calibration
    cal = pd.concat([csv(SENS / f"calibration_{t}.csv") for t in DOMAINS], ignore_index=True)
    rows = []
    for t in DOMAINS:
        z = cal[(cal.target == t) & (cal.n_labeled == 1000) & (cal["mode"] == "full_ft")]
        a100 = z[z.n_calibration == 100]
        a500 = z[z.n_calibration == 500]
        rows.append([
            DISPLAY[t],
            f"{a100.source_fpr_row.mean():.3f}/{a100.source_tpr_row.mean():.3f}",
            f"{a100.fpr_row.mean():.3f}/{a100.tpr_row.mean():.3f}",
            f"{a500.fpr_row.mean():.3f}/{a500.tpr_row.mean():.3f}",
        ])
    export_table(
        "target_calibration",
        "Row-level FPR/TPR after disjoint target benign calibration for Full-FT at N=1000.",
        "tab:target_calibration",
        "lrrr",
        ["Target", "Source FPR/TPR", "+100 groups FPR/TPR", "+500 groups FPR/TPR"],
        rows,
    )

    # 7. Passive support sampling (S3)
    sampling = pd.concat([csv(SENS / f"sampling_{t}.csv") for t in DOMAINS], ignore_index=True)
    rows = []
    for t in DOMAINS:
        z = sampling[(sampling.target == t) & (sampling.n_labeled == 100) & (sampling.stage == "S3")]
        rows.append([
            DISPLAY[t],
            *[f"{z[z.sampling == p].group_auroc.mean():.3f}" for p in ("balanced", "uniform_group", "row_arrival")],
        ])
    export_table(
        "passive_sampling",
        "S3 group-level AUROC at N=100 under balanced, uniform-group, and passive row-arrival sampling.",
        "tab:passive_sampling",
        "lrrr",
        ["Target", "Balanced", "Uniform group", "Row arrival"],
        rows,
    )

    # 8. Passive neural adaptation (RQ4)
    neural = csv(SENS / "passive_neural_coordinates.csv")
    rows = []
    for t in DOMAINS:
        for m in ("full_ft", "target_only"):
            z = neural[(neural.target == t) & (neural["mode"] == m)]
            rows.append([
                DISPLAY[t],
                MODE_LABELS[m],
                f"{z.balanced_auroc_row.mean():.3f}",
                f"{z.auroc_row.mean():.3f}",
                f"{z.delta_auroc_row.mean():+.3f}",
                f"{z.auroc_group.mean():.3f}",
            ])
    export_table(
        "passive_neural_rq4",
        "Neural adaptation under passive group sampling at N=100 (15 paired runs per cell).",
        "tab:passive_neural_rq4",
        "llrrrr",
        ["Target", "Mode", "Balanced\nrow AUROC", "Passive\nrow AUROC", "Difference", "Passive\ngroup AUROC"],
        rows,
        compact=True,
    )

    # 9. Operating-criterion grid sensitivity
    rows = []
    for ceiling in (0.01, 0.05, 0.10):
        rows.append([f"{ceiling:.2f}", *[int(gates(dep, fpr_ceiling=ceiling, tpr_floor=f).operating_pass.sum()) for f in (0.10, 0.20, 0.30)]])
    export_table(
        "gate_sensitivity",
        "Number of seed-averaged configurations (out of 13) passing on at least 3/4 domains across FPR/TPR thresholds.",
        "tab:gate_sensitivity",
        "lrrr",
        ["FPR ceiling", "TPR >= 0.10", "TPR >= 0.20", "TPR >= 0.30"],
        rows,
    )

    print(f"Exported 9 summary tables (CSV + LaTeX) and 2 auxiliary summaries to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
