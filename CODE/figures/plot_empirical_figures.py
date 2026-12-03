"""Render empirical Figures 2-8 from the archived experiment records.

Outputs default to RESULTS/reruns/figures. Archived metrics are read-only; no
traffic arrays, checkpoints, or model training are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from CODE.analysis.output_paths import output_directory
from CODE.analysis.paper_results import (
    RQ1, Q, CONTROL, STAIR, DEPLOY, SENS, DOMAINS, DISPLAY, METHODS, METHOD_DISPLAY,
    SEEDS, SUPPORT_SEEDS,
)

COLORS = dict(zip(DOMAINS, ("#3567a8", "#1b9e77", "#d89000", "#c44e52")))
STEMS = {
    2: "fig2_target_group_auroc_heatmap",
    3: "fig3_source_target_contrast",
    4: "fig4_row_group_estimand",
    5: "fig5_qtransport_paired_deltas",
    6: "fig6_staircase_heatmap",
    7: "fig7_deployment_operating_points",
    8: "fig8_deployment_all_runs",
}
INPUTS = set()


def read_csv(path):
    INPUTS.add(path)
    return pd.read_csv(path)


def read_json(path):
    INPUTS.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main_matrix():
    frame = read_csv(RQ1 / "lodo_main_matrix.csv")
    # Three-seed means are the plotted unit. Check them against the per-seed data.
    columns = ("in_auroc", "cross_auroc", "cross_unique_auroc")
    for row in frame.itertuples():
        records = [read_json(RQ1 / f"per_cell/{row.method}_{row.target}/seed{s}.json")
                   for s in (2026, 2027, 2028)]
        for column in columns:
            mean = np.mean([record[column] for record in records])
            if not np.isclose(mean, getattr(row, column + "_mean"), atol=1e-12, rtol=0):
                raise ValueError(f"Archived seed mean differs: {row.method}/{row.target}/{column}")
    return frame


def heatmap(ax, values, xlabels, ylabels, vmin, vmax=1, straddle=None):
    mesh = ax.pcolormesh(values, cmap="BrBG", norm=TwoSlopeNorm(vmin=vmin, vcenter=.5, vmax=vmax),
                         edgecolors="white", linewidth=.7, shading="flat")
    ax.set_xticks(np.arange(len(xlabels)) + .5, xlabels)
    ax.set_yticks(np.arange(len(ylabels)) + .5, ylabels)
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        rgb = mesh.cmap(mesh.norm(value))[:3]
        color = "white" if np.dot(rgb, [.299, .587, .114]) < .57 else "#1f1f1f"
        mark = "*" if (straddle is not None and straddle[i, j]) else ""
        ax.text(j + .5, i + .5, f"{value:.3f}{mark}", ha="center", va="center", color=color, fontsize=10.4, fontweight="semibold")
    return mesh


def figure2():
    frame = main_matrix()
    values = frame.pivot(index="method", columns="target", values="cross_unique_auroc_mean").loc[list(METHODS), list(DOMAINS)]
    straddle = np.zeros(values.shape, dtype=bool)
    for i, m in enumerate(METHODS):
        for j, t in enumerate(DOMAINS):
            s_vals = [read_json(RQ1 / f"per_cell/{m}_{t}/seed{s}.json")["cross_unique_auroc"] for s in (2026, 2027, 2028)]
            straddle[i, j] = (min(s_vals) < 0.5) and (max(s_vals) > 0.5)
    fig, ax = plt.subplots(figsize=(7.05, 4.35))
    fig.subplots_adjust(left=.20, right=.865, bottom=.24, top=.98)
    mesh = heatmap(ax, values.to_numpy(), [DISPLAY[t] for t in DOMAINS], [METHOD_DISPLAY[m] for m in METHODS], 0, straddle=straddle)
    ax.set(xlabel="Held-out target benchmark", ylabel="Source-trained method")
    cax = fig.add_axes([.89, .30, .022, .61])
    colorbar = fig.colorbar(mesh, cax=cax, label="Target group AUROC")
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    fig.text(.53, .042, "Center = 0.5; cells average three seeds (* indicates individual seeds straddle 0.5).", ha="center", fontsize=9.5, color="#3b3b3b")
    return fig, frame[["method", "target", "cross_unique_auroc_mean"]], "Three training seeds per method-target cell; duplicate-group AUROC (* marks cells straddling 0.5 across seeds)."


def figure3():
    frame = main_matrix().sort_values(["target", "method"])
    domains = tuple(reversed(DOMAINS))
    fig, ax = plt.subplots(figsize=(7.15, 5.15))
    fig.subplots_adjust(left=.12, right=.985, bottom=.19, top=.89)
    ax.set(xlim=(0, 1.04), ylim=(-.45, 3.45), xlabel="Row-level AUROC", ylabel="Held-out benchmark")
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.set_yticks(range(4), [DISPLAY[t] for t in domains])
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="x", color="#d0d0d0", linewidth=.9, zorder=0)
    for i, target in enumerate(domains):
        rows = frame[frame.target == target]
        for offset, row in zip(np.linspace(-.24, .24, 7), rows.itertuples()):
            y = i + offset
            line, = ax.plot([row.in_auroc_mean, row.cross_auroc_mean], [y, y], color="#c2c2c2", lw=.95, alpha=.75, zorder=2)
            line.set_gid(f"method_{target}_{row.method}")
            ax.scatter(row.in_auroc_mean, y, marker="o", s=24, facecolors="white", edgecolors=COLORS[target], alpha=.72, linewidths=1.1, zorder=4)
            ax.scatter(row.cross_auroc_mean, y, marker="s", s=24, color=COLORS[target], alpha=.72, edgecolors="white", linewidths=.4, zorder=4)
        source, target_row = rows.in_auroc_mean.mean(), rows.cross_auroc_mean.mean()
        line, = ax.plot([source, target_row], [i, i], color=COLORS[target], lw=3.8, alpha=.92, zorder=5)
        line.set_gid(f"mean_{target}")
        ax.scatter(source, i, marker="o", s=98, facecolors="white", edgecolors="#111111", linewidths=1.6, zorder=6)
        ax.scatter(target_row, i, marker="s", s=98, color="#111111", edgecolors="white", linewidths=.85, zorder=6)
        ax.text(max(0.015, target_row - 0.025), i + 0.13, f"{target_row:.2f}", ha="right", va="bottom", fontsize=9.8, fontweight="bold", color="#111111", zorder=7)
    ax.axvline(.5, color="#444444", ls="--", lw=1.1, zorder=5).set_gid("chance_0_5")
    ax.text(.508, 3.40, "chance", va="bottom", fontsize=10.0, color="#444444")
    handles = [Line2D([], [], marker="o", markersize=6.8, markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.5, linestyle="none", label="Source mean (thick)"),
               Line2D([], [], marker="s", markersize=6.8, color="#111111", linestyle="none", label="Target mean (thick)"),
               Line2D([], [], color="#999999", lw=1.3, label="Method (3-seed mean)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=3, frameon=False, fontsize=10.2, handlelength=1.45, columnspacing=1.2, handletextpad=.45, borderaxespad=0)
    fig.text(.50, .058, "Faint thin lines / small markers: seven individual methods (3-seed means).", ha="center", fontsize=9.3, color="#3b3b3b")
    fig.text(.50, .018, "Bold thick segments / black markers: seven-method benchmark mean (annotated).", ha="center", fontsize=9.3, color="#3b3b3b")
    values = frame[["method", "target", "in_auroc_mean", "cross_auroc_mean"]].copy()
    means = values.groupby("target", as_index=False)[["in_auroc_mean", "cross_auroc_mean"]].mean().assign(method="mean")
    return fig, pd.concat([values, means], ignore_index=True), "Both endpoints use row AUROC; three seeds per method, then an equal mean over seven methods."


def figure4():
    frame = main_matrix()
    fig, ax = plt.subplots(figsize=(5.20, 5.05))
    fig.subplots_adjust(left=.17, right=.98, bottom=.15, top=.98)
    for target in DOMAINS:
        rows = frame[frame.target == target]
        ax.scatter(rows.cross_auroc_mean, rows.cross_unique_auroc_mean, s=54, color=COLORS[target], alpha=.9, edgecolors="white", linewidths=.7, label=DISPLAY[target], zorder=3)
    ax.plot([.08, .72], [.08, .72], ":", color="#888888", lw=1.25, label="Equal estimands")
    ax.axhline(.5, color="#555555", ls="--", lw=1.05)
    ax.axvline(.5, color="#555555", ls="--", lw=1.05)
    ax.set(xlim=(.08, .72), ylim=(.08, .72), xlabel="Row-level target AUROC", ylabel="Duplicate-group target AUROC")
    ax.set_xticks(np.arange(.1, .71, .1)); ax.set_yticks(np.arange(.1, .71, .1))
    ax.set_aspect("equal"); ax.grid(color="#cccccc", lw=.8)
    for method, target, label, textxy in [("coral", "cic", "CORAL / CIC", (.13, .59)), ("dann", "ton", "DANN-source / ToN", (.31, .665))]:
        row = frame[(frame.method == method) & (frame.target == target)].iloc[0]
        ax.annotate(label, (row.cross_auroc_mean, row.cross_unique_auroc_mean), xytext=textxy, fontsize=9.5, arrowprops=dict(arrowstyle="-", color="#666666", lw=1.05))
    ax.legend(loc="lower right", fontsize=9.4, framealpha=.88)
    return fig, frame[["method", "target", "cross_auroc_mean", "cross_unique_auroc_mean"]], "28 method-target points; both coordinates average the same three training seeds."


def figure5():
    q = pd.DataFrame(read_json(Q / "metrics_long.json"))
    native = pd.DataFrame(read_json(CONTROL / "metrics.json")).rename(columns={"source_seed": "seed"})
    qcdf = read_csv(SENS / "qtransport_cdf_controls.csv")
    controls = [
        ("Q-Source-CDF (Φd)", qcdf, "q_source_cdf_only", .25, "o"),
        ("Per-source Native78", native, "native78_expert_median", 0, "D"),
        ("Shared Native78", native, "native78_shared_expert_median", -.25, "s"),
    ]
    rows = []
    fig, ax = plt.subplots(figsize=(7.55, 4.45))
    fig.subplots_adjust(left=.092, right=.765, bottom=.15, top=.84)
    domains = tuple(reversed(DOMAINS))
    for i, target in enumerate(domains):
        color = COLORS[target]
        a = q[(q.target == target) & (q.method == "q_expert_median_inductive")].set_index("seed").loc[list(SEEDS), "group_auroc"]
        for name, source, method, offset, marker in controls:
            b = source[(source.target == target) & (source.method == method)].set_index("seed").loc[list(SEEDS), "group_auroc"]
            delta = a - b
            y = i + offset
            ax.scatter(delta, y + np.linspace(-.065, .065, len(delta)), s=18, color=color,
                       alpha=.40, edgecolors="none", zorder=3).set_gid(f"seeds_{target}_{method}")
            ax.errorbar(delta.mean(), y, xerr=delta.std(ddof=1), fmt=marker, color=color,
                        markersize=6.7, markeredgecolor="white", markeredgewidth=.8,
                        capsize=3.0, elinewidth=1.65, zorder=4)
            wins = int((delta > 0).sum())
            for x, value in ((1.16, f"{delta.mean():+.3f}".replace("-", "−")), (1.31, f"{wins}/9")):
                ax.text(x, y, value, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5)
            rows.extend(dict(target=target, seed=int(seed), comparison=name, delta=float(value)) for seed, value in delta.items())
    for x, label in ((1.16, "Mean Δ"), (1.31, "Wins")):
        ax.text(x, 1.025, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=9.8, fontweight="semibold")
    ax.set(xlim=(-.30, .61), ylim=(-.48, 3.48),
           xlabel="Paired target group-AUROC difference (Q-TRANSPORT − control)")
    ax.set_yticks(range(4), [DISPLAY[t] for t in domains])
    ax.set_xticks(np.arange(-.2, .61, .2))
    ax.tick_params(axis="y", length=0, pad=7)
    ax.grid(axis="x", color="#e0e0e0", linewidth=.7)
    ax.axvline(0, color="#444444", ls="--", lw=1.10, zorder=2)
    handles = [Line2D([], [], marker=marker, color="#333333", markeredgecolor="white",
                      markersize=7, lw=1.55, label=name.replace("Φd", r"$\Phi_d$"))
               for name, _, _, _, marker in controls]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.50, .995),
               ncol=3, frameon=False, fontsize=10, handlelength=1.45, columnspacing=1.5)
    return fig, pd.DataFrame(rows), "108 paired seed differences across three key zero-target controls (Q-Source-CDF isolating target rank mapping, Per-source Native78, and Shared Native78); paired means and sample SDs (ddof=1)."


def figure6():
    frame = read_csv(STAIR / "staircase_metrics.csv")
    grouped = frame.groupby(["target", "n_labeled", "stage"]).auroc_eval_group
    if not grouped.size().eq(len(SUPPORT_SEEDS)).all():
        raise ValueError("Each staircase cell must contain five support seeds")
    stages = ["S0", "S1", "S2", "S3"]
    stage_labels = ["S0\n7 scores", "S1\n7 signs", "S2\n7-score LR", "S3\n78-D LR"]
    stage_x = [0.0, 1.10, 2.25, 3.75]
    budgets = [(20, "o", "-", -.22), (50, "s", "--", 0), (100, "D", ":", .22)]
    fig, axes = plt.subplots(2, 2, figsize=(7.55, 4.96), sharex=True, sharey=True)
    fig.subplots_adjust(left=.099, right=.982, bottom=.119, top=.854, wspace=.13, hspace=.32)
    summary_rows = []
    for panel, ax, target in zip("abcd", axes.flat, DOMAINS):
        color = COLORS[target]
        sub = frame[frame.target == target]
        s0_val = float(sub[sub.stage == "S0"].auroc_eval_group.iloc[0])
        ax.grid(axis="y", color="#dedede", linewidth=.7)
        ax.axhline(.5, color="#555555", ls="--", lw=1.05, zorder=2)
        ax.axvline(3.0, color="#888888", ls=":", lw=1.0)
        summary_rows.append(dict(target=target, n_labeled=0, stage="S0",
                                 group_auroc_mean=s0_val, group_auroc_sd=0.0))
        for n, marker, line_style, offset in budgets:
            xs = [stage_x[0]]
            means = [s0_val]
            for stage, center in zip(stages[1:], stage_x[1:]):
                vals = sub[(sub.n_labeled == n) & (sub.stage == stage)].sort_values("support_seed").auroc_eval_group.to_numpy()
                x = center + offset
                draw_x = x + np.linspace(-.078, .078, len(vals))
                ax.scatter(draw_x, vals, s=15, color=color, alpha=.38, edgecolors="none",
                           zorder=3).set_gid(f"draws_{target}_{stage}_{n}")
                mean, sd = float(vals.mean()), float(vals.std(ddof=1))
                ax.errorbar(x, mean, yerr=sd, fmt=marker, color=color, markersize=5.9,
                            markeredgecolor="#333333", markeredgewidth=.55, elinewidth=1.25,
                            capsize=2.7, zorder=5)
                xs.append(x)
                means.append(mean)
                summary_rows.append(dict(target=target, n_labeled=n, stage=stage,
                                         group_auroc_mean=mean, group_auroc_sd=sd))
            ax.plot(xs[:3], means[:3], color=color, ls=line_style, lw=1.35, zorder=4)
        ax.scatter([0], [s0_val], s=53, facecolors="white", edgecolors="#111111", linewidths=1.4, zorder=6)
        ax.set_title(f"({panel})  {DISPLAY[target]}", loc="left", fontsize=10.8, fontweight="semibold", pad=5)
        ax.set(xlim=(-.38, 4.19), ylim=(0, 1.045))
        ax.set_xticks(stage_x, stage_labels)
        ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(axis="x", labelsize=9.2, pad=4)
    fig.supylabel("Target group AUROC", x=.018, y=.52, fontsize=11.2)
    handles = [Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#111111",
                      markeredgewidth=1.4, markersize=6.5, linestyle="none", label="S0 (no target labels)")]
    handles.extend(Line2D([], [], marker=marker, color="#444444", ls=ls, markersize=5.5,
                          lw=1.45, label=f"N = {n}") for n, marker, ls, _ in budgets)
    handles.append(Line2D([], [], marker="o", ls="none", color="#999999", markersize=3.8, label="Support draw"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .998),
               ncol=5, frameon=False, fontsize=9.8, handlelength=1.5, columnspacing=1.16)
    return fig, pd.DataFrame(summary_rows), "Four domain panels showing five-support-seed means, within-cell sample SDs (ddof=1), and all 180 S1-S3 individual seed runs (S3 separated from S0-S2 score-space lines)."


def _twoway_se(sub_df: pd.DataFrame, col: str) -> float:
    vals = sub_df[col].to_numpy(dtype=float)
    if len(vals) <= 3 or int(sub_df["n_labeled"].iloc[0]) == 0:
        return float(vals.std(ddof=1) / np.sqrt(len(vals)))
    piv = sub_df.pivot(index="checkpoint_seed", columns="support_seed", values=col).to_numpy(dtype=float)
    n_i, n_j = piv.shape
    gm = piv.mean()
    rm = piv.mean(axis=1, keepdims=True)
    cm = piv.mean(axis=0, keepdims=True)
    msa = n_j * np.sum((rm - gm) ** 2) / (n_i - 1)
    msb = n_i * np.sum((cm - gm) ** 2) / (n_j - 1)
    mse = np.sum((piv - rm - cm + gm) ** 2) / ((n_i - 1) * (n_j - 1))
    naive_var = vals.var(ddof=1) / (n_i * n_j)
    return float(np.sqrt(max((msa + msb - mse) / (n_i * n_j), naive_var)))


BENCHMARK_MARKERS = dict(zip(DOMAINS, ("o", "s", "D", "^")))
FPR_LIMIT, TPR_FLOOR = .05, .20
PASS_SHADE = "#edf2f0"


def operating_axes(ax, *, compact=False):
    ax.set_xscale("symlog", linthresh=1e-4)
    # Leave room for the whole marker at a genuine zero rate.
    ax.set(xlim=(-1.8e-5, 1.09), ylim=(-.045, 1.05))
    if compact:
        ax.set_xticks([0, .001, FPR_LIMIT, 1], ["0", "10⁻³", "0.05", "1"])
    else:
        ax.set_xticks([0, 1e-4, .001, .01, FPR_LIMIT, .2, 1], ["0", "10⁻⁴", "10⁻³", "10⁻²", "0.05", "0.2", "1"])
    ax.set_yticks([0, TPR_FLOOR, .5, 1], ["0", "0.2", "0.5", "1"])
    ax.fill_between([0, FPR_LIMIT], TPR_FLOOR, 1, color=PASS_SHADE, zorder=0)
    ax.grid(color="#e0e0e0", linewidth=.65)
    ax.axvline(FPR_LIMIT, color="#555555", ls="--", lw=.95, zorder=2)
    ax.axhline(TPR_FLOOR, color="#555555", ls="--", lw=.95, zorder=2)
    ax.tick_params(length=2.8, pad=3.2, labelsize=10.2 if compact else 9.8)


def operating_key(region_label):
    return [
        Line2D([], [], marker="o", ls="none", color="#444444", markersize=6.0, label="Full-FT"),
        Line2D([], [], marker="o", ls="none", color="#444444", markerfacecolor="none",
               markersize=6.8, label="Target-only"),
        Patch(facecolor=PASS_SHADE, edgecolor="#999999", label=region_label),
    ]


def figure7():
    raw = read_csv(DEPLOY / "coordinate_rows.csv")
    cell_rows = []
    for (target, n_lab, mode), grp in raw.groupby(["target", "n_labeled", "mode"], sort=True):
        cell_rows.append(dict(
            target=target,
            n_labeled=int(n_lab),
            mode=mode,
            source_threshold_fpr_row=float(grp.source_threshold_fpr_row.mean()),
            source_threshold_tpr_row=float(grp.source_threshold_tpr_row.mean()),
            fpr_se=_twoway_se(grp, "source_threshold_fpr_row"),
            tpr_se=_twoway_se(grp, "source_threshold_tpr_row"),
        ))
    frame = pd.DataFrame(cell_rows)
    rates = frame[["source_threshold_fpr_row", "source_threshold_tpr_row"]].to_numpy()
    if len(frame) != 52 or not np.isfinite(rates).all() or ((rates < 0) | (rates > 1)).any():
        raise ValueError("Expected 52 finite seed-averaged operating points in [0, 1]")
    fig, axes = plt.subplots(2, 4, figsize=(7.65, 4.78), sharex=True, sharey=True)
    fig.subplots_adjust(left=.088, right=.985, bottom=.165, top=.905, wspace=.23, hspace=.36)
    budgets = sorted(frame.n_labeled.unique())
    if len(budgets) != 7 or budgets[0] != 0:
        raise ValueError("Expected zero-shot and six positive label budgets")
    for ax, budget in zip(axes.flat, budgets):
        operating_axes(ax, compact=True)
        ax.tick_params(labelbottom=True)
        title = f"N = {budget}" if budget else "N = 0 (zero-shot)"
        ax.set_title(title, loc="left", fontsize=11.1, fontweight="semibold", pad=5.5)
        for cell in frame[frame.n_labeled == budget].itertuples():
            x, y = cell.source_threshold_fpr_row, cell.source_threshold_tpr_row
            color = COLORS[cell.target]
            # The displayed interval stops at the physical limits of a rate.
            xerr = [[min(x, cell.fpr_se)], [min(1 - x, cell.fpr_se)]]
            yerr = [[min(y, cell.tpr_se)], [min(1 - y, cell.tpr_se)]]
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color,
                        elinewidth=1, alpha=.68, capsize=2.0, zorder=3)
            hollow = cell.mode == "target_only"
            point = ax.scatter(x, y, marker=BENCHMARK_MARKERS[cell.target], s=56 if hollow else 36,
                               facecolors="none" if hollow else color, edgecolors=color if hollow else "#333333",
                               linewidths=1.25 if hollow else .5, zorder=5 if hollow else 4)
            point.set_gid(f"mean_{cell.target}_{cell.mode}_{budget}")
    key_ax = axes.flat[-1]
    key_ax.set_axis_off()
    domain_handles = [Line2D([], [], marker=BENCHMARK_MARKERS[t], ls="none", color=COLORS[t],
                             markersize=6.8, label=DISPLAY[t]) for t in DOMAINS]
    domains = key_ax.legend(handles=domain_handles, loc="upper left", ncol=2, fontsize=10.1,
                            frameon=False, columnspacing=.65, handlelength=1, handletextpad=.34, borderpad=.2)
    key_ax.add_artist(domains)
    key_ax.text(.04, .575, "Bars show ±1 SE", transform=key_ax.transAxes, fontsize=10.0, color="#444444")
    key_ax.legend(handles=operating_key("FPR ≤ 0.05\nTPR ≥ 0.20"), loc="lower left", frameon=False, fontsize=10.0,
                  handlelength=1.25, handletextpad=.4, borderpad=.2, labelspacing=.40)
    fig.supylabel("Target TPR", x=.015, y=.525, fontsize=11.6)
    fig.supxlabel("Target FPR (symlog, linear up to 10⁻⁴)", x=.535, y=.042, fontsize=11.6)
    return fig, frame, "52 seed-mean operating points by label budget at the transferred source threshold. Bars span one crossed-design SE for adapted runs and one three-checkpoint SE for zero-shot."


def figure8():
    raw = read_csv(DEPLOY / "coordinate_rows.csv")
    passed = (raw.source_threshold_fpr_row <= FPR_LIMIT) & (raw.source_threshold_tpr_row >= TPR_FLOOR)
    budgets = sorted(raw.loc[raw.n_labeled > 0, "n_labeled"].unique()) or [10, 20, 50, 100, 500, 1000]
    design = pd.MultiIndex.from_product([("full_ft", "target_only"), DOMAINS, budgets],
                                        names=["mode", "target", "n_labeled"])
    counts = raw.assign(passed=passed).groupby(list(design.names)).passed.agg(["sum", "size"]).reindex(design, fill_value=0)
    cmap = LinearSegmentedColormap.from_list("joint_pass_fraction", ["#f5f5f5", "#80cdc1", "#01665e"])

    fig = plt.figure(figsize=(7.55, 6.30))
    sections = fig.add_gridspec(2, 1, height_ratios=(1, 2.10), left=.100, right=.980,
                                bottom=.093, top=.894, hspace=.58)
    heatmaps = sections[0].subgridspec(1, 2, wspace=.25)
    for col, (mode, title) in enumerate((("full_ft", "Full-FT"), ("target_only", "Target-only"))):
        ax = fig.add_subplot(heatmaps[col])
        cells = counts.loc[mode]
        hits = cells["sum"].unstack().reindex(index=DOMAINS, columns=budgets)
        totals = cells["size"].unstack().reindex_like(hits)
        rates = hits / totals
        ax.pcolormesh(rates.to_numpy(), cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=.7)
        for (row, column), rate in np.ndenumerate(rates.to_numpy()):
            label = "–" if np.isnan(rate) else f"{hits.iat[row, column]:.0f}/{totals.iat[row, column]:.0f}"
            color = "white" if np.isfinite(rate) and np.dot(cmap(rate)[:3], [.299, .587, .114]) < .52 else "#222222"
            ax.text(column + .5, row + .5, label, color=color, ha="center", va="center", fontsize=9.5)
        ax.set_xticks(np.arange(len(budgets)) + .5, budgets)
        ax.set_yticks(np.arange(len(DOMAINS)) + .5, [DISPLAY[t] for t in DOMAINS])
        ax.invert_yaxis()
        ax.tick_params(length=0, pad=4, labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", fontsize=10.6, fontweight="semibold", pad=5)
    fig.text(.100, .979, "(a)  Runs meeting both bounds by label budget",
             va="top", fontsize=11.2, fontweight="semibold")
    zero_shot = raw["mode"] == "zero_shot"
    if zero_shot.any():
        fig.text(.98, .978, f"Zero-shot (all targets)  {passed[zero_shot].sum()}/{zero_shot.sum()}",
                 ha="right", va="top", fontsize=9.5)

    scatter_grid = sections[1].subgridspec(2, 2, wspace=.15, hspace=.46)
    for idx, target in enumerate(DOMAINS):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(scatter_grid[row, col])
        operating_axes(ax)
        ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
        ax.set_title(DISPLAY[target], loc="left", fontsize=10.6, fontweight="semibold", pad=5)
        runs = raw[raw.target == target]
        for mode in ("full_ft", "target_only", "zero_shot"):
            pts = runs[runs["mode"] == mode]
            color = COLORS[target]
            if mode == "zero_shot":
                style = dict(marker="x", s=25, color="#222222", linewidths=1.1, zorder=5)
            elif mode == "target_only":
                style = dict(marker=BENCHMARK_MARKERS[target], s=23, facecolors="none", edgecolors=color,
                             linewidths=.85, alpha=.67, zorder=4)
            else:
                style = dict(marker=BENCHMARK_MARKERS[target], s=16, color=color,
                             edgecolors="none", alpha=.48, zorder=3)
            ax.scatter(pts.source_threshold_fpr_row, pts.source_threshold_tpr_row,
                       **style).set_gid(f"runs_{target}_{mode}")
    box = sections[1].get_position(fig)
    heading_y = box.y1 + .075
    fig.text(.100, heading_y, "(b)  Individual runs", va="center", fontsize=11.2, fontweight="semibold")
    handles = [Line2D([], [], marker="x", ls="none", color="#222222", markersize=5.6, label="Zero-shot"),
               *operating_key("FPR ≤ 0.05, TPR ≥ 0.20")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.985, heading_y), ncol=4,
               frameon=False, fontsize=8.9, handlelength=1.1, columnspacing=.8, handletextpad=.35, borderaxespad=0)
    fig.supylabel("Target TPR", x=.018, y=(box.y0 + box.y1) / 2, fontsize=11.2)
    fig.supxlabel("Target FPR (symlog, linear up to 10⁻⁴)", x=.54, y=.023, fontsize=11.2)
    values = raw[["target", "n_labeled", "mode", "checkpoint_seed", "support_seed",
                  "source_threshold_fpr_row", "source_threshold_tpr_row"]]
    summary = (f"Empirical joint-pass counts by target, budget, and adaptation mode, with all {len(raw)} raw "
               f"operating points ({(~zero_shot).sum()} adapted, {zero_shot.sum()} zero-shot). "
               "Both bounds are applied to each individual run.")
    return fig, values, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "RESULTS/reruns/figures")
    parser.add_argument("--figures", type=int, choices=tuple(STEMS), nargs="+", default=list(STEMS))
    parser.add_argument("--png", action="store_true", help="also export 200-dpi previews")
    parser.add_argument("--results-root", type=Path, default=ROOT / "RESULTS_PAPER")
    args = parser.parse_args()
    from CODE.analysis import paper_results as results
    results.configure_results(args.results_root)
    globals().update({name: getattr(results, name) for name in ("RQ1", "Q", "CONTROL", "STAIR", "DEPLOY", "SENS")})
    try: out = output_directory(args.output_dir)
    except ValueError as error: parser.error(str(error))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2, "axes.labelsize": 11.2, "xtick.labelsize": 10.0, "ytick.labelsize": 10.2, "axes.edgecolor": "#cccccc", "axes.linewidth": .85, "xtick.color": "#222222", "ytick.color": "#222222", "text.color": "#222222", "axes.labelcolor": "#222222", "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "nids-paper-figures"})
    manifest = {"generator": "CODE/figures/plot_empirical_figures.py", "figures": []}
    for number in dict.fromkeys(args.figures):
        INPUTS.clear()
        fig, values, interpretation = globals()[f"figure{number}"]()
        stem = STEMS[number]
        outputs = []
        for extension in (["pdf", "svg", "png"] if args.png else ["pdf", "svg"]):
            path = out / f"{stem}.{extension}"
            fig.savefig(path, dpi=200)
            outputs.append(path)
        path = out / f"{stem}.csv"; values.to_csv(path, index=False); outputs.append(path)
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        manifest["figures"].append(dict(number=number, aggregation=interpretation,
            inputs=[dict(path=results.input_path(p), sha256=sha(p)) for p in sorted(INPUTS)],
            outputs=[dict(path=p.name, sha256=sha(p)) for p in outputs]))
        plt.close(fig)
        print(f"Rendered {stem}: {len(values)} plotted records")
    (out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
