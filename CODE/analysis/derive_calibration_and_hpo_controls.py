"""Derive split-budget, label-blind clustering, low-FPR ROC bootstrap, HPO-20, and source-calibration tables.

Generates five read-only sensitivity CSVs from archived splits, frozen Stage-3 /
RQ4 checkpoints, and processed NFv2 arrays without mutating any frozen evidence:
  1. split_prevalence_and_benign_budget.csv (16 rows: 4 benchmarks x 4 partitions
     [train, val, test, retained] with exact row/EDG benign counts, attack shares,
     and maximum allowed FP counts at 0.1%, 1%, and 5% FPR).
  2. coarse_blind_and_test_split_audit.csv (84 rows: all Stage-3 checkpoints
     comparing label-blind equal-cluster weighting w_i = 1/n_c against
     (template, class) weighting on both retained and fixed 10% test splits,
     plus mixed-label cluster fractions).
  3. rq4_low_fpr_roc_uncertainty.csv (480 rows: N>=50 adapted checkpoints with
     row- and EDG-level low-FPR ROC operating points, realized FP counts,
     Clopper-Pearson bounds, EDG-block bootstrap 95% intervals, and pre-adaptation
     static threshold tau_0 vs. post-adaptation re-selected threshold tau_c).
  4. dg_hpo20_sensitivity.csv (28 rows: all 28 Stage-3 method-target cells with
     448-run 8-HP archive diagnostics plus 20-configuration DomainBed search
     expansion for ERM-cw, DANN-source, CORAL, and GroupDRO on UNSW and CIC).
   5. ton_val_edg_threshold_audit.csv (480 rows: N>=50 adapted checkpoints auditing
      row- vs. EDG-level operational source-threshold re-selection and sensitivity
      to excluding or unit-weighting ToN's single 19,819-row benign validation EDG).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr
from sklearn.metrics import roc_auc_score
import torch
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "CODE/common")]

from nidsbed.algorithms.erm import ERM
from nidsbed.calibration import scores_from_logits
from nidsbed.data_utils import (
    apply_source_train_preprocessor,
    fit_source_train_preprocessor,
    load_domain_split,
    unique_row_weights,
)
from nidsbed.datasets import (
    FEW_SHOT_POLICY_GROUP_NESTED,
    GPUResidentBatchIterator,
    LODODataLoader,
)
from nidsbed.lib.hp_space import sample_hp_configs
from nidsbed.lib.misc import get_class_weights, seed_everything
from nidsbed.model_selection import (
    evaluate_full,
    evaluate_source_val_macro_avg,
    metrics_at_fixed_threshold,
    predict_logits_batched,
    select_threshold_at_max_fpr,
)
from CODE.analysis.roc_oracle import (
    bootstrap_admissible_counts,
    presorted_weighted_tpr,
    select_weighted_fpr_cutoff,
    weighted_tpr_at_fpr,
)
from CODE.analysis.derive_shift_and_cluster_diagnostics import class_cluster_weights, make_coarse_keys
from CODE.analysis.output_paths import output_directory
from CODE.analysis import rq4_inputs
from CODE.experiment_stage3.train import get_algorithm_class, needs_domain_balanced_batch

DOMAINS = ("unsw", "cic", "bot", "ton")
METHODS = ("erm", "dann", "coral", "groupdro", "irm", "fishr", "boda")
HPO20_CELLS = (
    ("unsw", "erm"),
    ("unsw", "dann"),
    ("unsw", "coral"),
    ("unsw", "groupdro"),
    ("cic", "erm"),
    ("cic", "coral"),
)
HPO20_TRIAL_SEED = 42
SEARCH_SEEDS = (42, 123)
MODEL_SEEDS = (2026, 2027, 2028)
SUPPORT_SEEDS = (11, 23, 37, 53, 71)
HIGH_BUDGETS = (50, 100, 500, 1000)
MODES = ("full_ft", "target_only")


def resolve_paths(
    data_dir: Path | None, stage3_root: Path | None, adaptation_root: Path | None
) -> tuple[Path, Path, Path]:
    data_dir = data_dir or ROOT / "DATA/nfv2_processed"
    stage3_root = stage3_root or rq4_inputs.RERUNS / "stage3"
    adaptation_root = adaptation_root or rq4_inputs.RERUNS / "adaptation"
    return data_dir, stage3_root, adaptation_root


def clopper_pearson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(0.95, k + 1, n - k))


def derive_split_prevalence_and_benign_budget(data_dir: Path, out: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for d in DOMAINS:
        y = np.asarray(np.load(data_dir / f"{d}_y.npy"), dtype=np.int8)
        sp = load_domain_split(data_dir, d)
        gid = np.asarray(sp["row_group_id"])
        parts = [
            ("train", sp["train_idx"]),
            ("val", sp["val_idx"]),
            ("test", sp["test_idx"]),
            ("retained", np.arange(len(y), dtype=np.int64)),
        ]
        for pname, idx in parts:
            yk = y[idx]
            gk, inv = np.unique(gid[idx], return_inverse=True)
            gy = np.zeros(len(gk), dtype=np.int8)
            gy[inv] = yk
            n_r = int(len(yk))
            n_r_atk = int((yk == 1).sum())
            n_r_ben = n_r - n_r_atk
            n_g = int(len(gk))
            n_g_atk = int((gy == 1).sum())
            n_g_ben = n_g - n_g_atk
            rows.append(
                dict(
                    target=d,
                    partition=pname,
                    n_rows=n_r,
                    n_benign_rows=n_r_ben,
                    n_attack_rows=n_r_atk,
                    row_attack_pct=100.0 * n_r_atk / n_r,
                    n_edgs=n_g,
                    n_benign_edgs=n_g_ben,
                    n_attack_edgs=n_g_atk,
                    edg_attack_pct=100.0 * n_g_atk / n_g,
                    max_fp_rows_fpr001=int(np.floor(0.001 * n_r_ben + 1e-12)),
                    max_fp_rows_fpr01=int(np.floor(0.01 * n_r_ben + 1e-12)),
                    max_fp_rows_fpr05=int(np.floor(0.05 * n_r_ben + 1e-12)),
                    max_fp_edgs_fpr001=int(np.floor(0.001 * n_g_ben + 1e-12)),
                    max_fp_edgs_fpr01=int(np.floor(0.01 * n_g_ben + 1e-12)),
                    max_fp_edgs_fpr05=int(np.floor(0.05 * n_g_ben + 1e-12)),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "split_prevalence_and_benign_budget.csv", index=False)
    print("Wrote split_prevalence_and_benign_budget.csv", flush=True)
    return df


def blind_cluster_weights(cluster_keys: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Label-blind equal-cluster weights w_i = 1 / n_{c(i)} plus mixed-cluster share."""
    _, inv = np.unique(cluster_keys, return_inverse=True)
    n_c = int(inv.max() + 1)
    cnt = np.bincount(inv, minlength=n_c)
    pos_cnt = np.bincount(inv, weights=(y == 1).astype(np.int64), minlength=n_c)
    mixed_frac = float(np.mean((pos_cnt > 0) & (pos_cnt < cnt)))
    return 1.0 / cnt[inv], n_c, mixed_frac


def derive_coarse_blind_and_test_split(
    data_dir: Path, stage3_root: Path, out: Path
) -> pd.DataFrame:
    feat_names = (
        (ROOT / "DATA/nfv2_processed/feature_names.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    xs = {d: np.load(data_dir / f"{d}_X.npy", mmap_mode="r") for d in DOMAINS}
    ys = {d: np.asarray(np.load(data_dir / f"{d}_y.npy"), dtype=np.int8) for d in DOMAINS}
    splits = {d: load_domain_split(data_dir, d) for d in DOMAINS}

    rows: list[dict] = []
    for target in DOMAINS:
        x_t = np.asarray(xs[target], dtype=np.float32)
        y_t = ys[target]
        sp = splits[target]
        te = sp["test_idx"]
        gid = sp["row_group_id"]

        rng = np.random.default_rng(202699 + DOMAINS.index(target))
        src_sample = np.concatenate(
            [
                np.asarray(
                    xs[d][
                        splits[d]["train_idx"][
                            rng.choice(
                                len(splits[d]["train_idx"]),
                                min(50000, len(splits[d]["train_idx"])),
                                replace=False,
                            )
                        ]
                    ],
                    dtype=np.float32,
                )
                for d in DOMAINS
                if d != target
            ],
            axis=0,
        )
        prep = fit_source_train_preprocessor(src_sample)
        sf, _ = apply_source_train_preprocessor(src_sample, prep)
        s_mean = sf.mean(axis=0, keepdims=True)
        s_std = np.where(sf.std(axis=0, keepdims=True) < 1e-6, 1.0, sf.std(axis=0, keepdims=True))

        k_log2 = make_coarse_keys(x_t, prep, s_mean, s_std, feat_names, "log2")
        k_sd05 = make_coarse_keys(x_t, prep, s_mean, s_std, feat_names, "sd05")

        w_log2_cls, n_log2 = class_cluster_weights(k_log2, y_t)
        w_log2_bld, _, mix_log2 = blind_cluster_weights(k_log2, y_t)

        w_sd05_cls, n_sd05 = class_cluster_weights(k_sd05, y_t)
        w_sd05_bld, _, mix_sd05 = blind_cluster_weights(k_sd05, y_t)

        # Fixed 10% target test split weights
        _, te_gid_inv = np.unique(gid[te], return_inverse=True)
        te_gid_cnt = np.bincount(te_gid_inv)
        w_te_edg = 1.0 / te_gid_cnt[te_gid_inv]

        w_te_log2_cls, _ = class_cluster_weights(k_log2[te], y_t[te])
        w_te_log2_bld, _, _ = blind_cluster_weights(k_log2[te], y_t[te])
        w_te_sd05_cls, _ = class_cluster_weights(k_sd05[te], y_t[te])
        w_te_sd05_bld, _, _ = blind_cluster_weights(k_sd05[te], y_t[te])

        n_edgs = int(len(np.bincount(gid)))
        print(
            f"Coarse blind/test {target}: log2={n_log2} (mixed={mix_log2:.3f}), "
            f"sd05={n_sd05} (mixed={mix_sd05:.3f})",
            flush=True,
        )

        for method in METHODS:
            for seed in MODEL_SEEDS:
                art = stage3_root / f"{method}_{target}/final/seed{seed}_artifacts"
                sc = np.load(art / "target_scores.npy")
                rows.append(
                    dict(
                        method=method,
                        target=target,
                        seed=seed,
                        n_retained_edgs=n_edgs,
                        n_log2_clusters=n_log2,
                        n_sd05_clusters=n_sd05,
                        mixed_cluster_frac_log2=mix_log2,
                        mixed_cluster_frac_sd05=mix_sd05,
                        retained_coarse_log2_class_auroc=float(
                            roc_auc_score(y_t, sc, sample_weight=w_log2_cls)
                        ),
                        retained_coarse_log2_blind_auroc=float(
                            roc_auc_score(y_t, sc, sample_weight=w_log2_bld)
                        ),
                        retained_coarse_sd05_class_auroc=float(
                            roc_auc_score(y_t, sc, sample_weight=w_sd05_cls)
                        ),
                        retained_coarse_sd05_blind_auroc=float(
                            roc_auc_score(y_t, sc, sample_weight=w_sd05_bld)
                        ),
                        test_edg_auroc=float(
                            roc_auc_score(y_t[te], sc[te], sample_weight=w_te_edg)
                        ),
                        test_coarse_log2_class_auroc=float(
                            roc_auc_score(y_t[te], sc[te], sample_weight=w_te_log2_cls)
                        ),
                        test_coarse_log2_blind_auroc=float(
                            roc_auc_score(y_t[te], sc[te], sample_weight=w_te_log2_bld)
                        ),
                        test_coarse_sd05_class_auroc=float(
                            roc_auc_score(y_t[te], sc[te], sample_weight=w_te_sd05_cls)
                        ),
                        test_coarse_sd05_blind_auroc=float(
                            roc_auc_score(y_t[te], sc[te], sample_weight=w_te_sd05_bld)
                        ),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(out / "coarse_blind_and_test_split_audit.csv", index=False)
    print("Wrote coarse_blind_and_test_split_audit.csv", flush=True)
    return df


# Shared NumPy-only ROC utilities (see CODE/analysis/roc_oracle.py for the FP budget rule).
_weighted_tpr_at_fpr_fast = weighted_tpr_at_fpr
_presorted_weighted_tpr_fast = presorted_weighted_tpr


def derive_rq4_low_fpr_uncertainty(
    data_dir: Path, stage3_root: Path, adaptation_root: Path, out: Path, n_boot: int = 5000,
    threshold_policies: Path = rq4_inputs.POLICIES,
) -> pd.DataFrame:
    pol = rq4_inputs.read_grid(threshold_policies, DOMAINS, HIGH_BUDGETS, MODES,
                               MODEL_SEEDS, SUPPORT_SEEDS)
    rows: list[dict] = []

    for target in DOMAINS:
        sp = load_domain_split(data_dir, target)
        te_idx = np.sort(sp["test_idx"])
        gids_te = sp["row_group_id"][te_idx]
        u_gids, te_inv = np.unique(gids_te, return_inverse=True)
        n_te_edgs = len(u_gids)
        mult_g = np.bincount(te_inv, minlength=n_te_edgs).astype(np.float64)

        # Precompute static pre-adaptation source cutoffs tau_0 from Stage-3 ERM checkpoints
        static_taus = {}
        for ms in MODEL_SEEDS:
            art = stage3_root / f"erm_{target}/final/seed{ms}_artifacts"
            sv_y = np.load(art / "source_val_labels.npy").astype(np.int64)
            sv_p = np.load(art / "source_val_scores.npy").astype(np.float64)
            sv_l = np.load(art / "source_val_logits.npy").astype(np.float64)
            sv_m = sv_l[:, 1] - sv_l[:, 0]
            tau0_p = float(select_threshold_at_max_fpr(sv_y, sv_p, 0.01)["threshold"])
            tau0_m = float(select_threshold_at_max_fpr(sv_y, sv_m, 0.01)["threshold"])
            static_taus[ms] = (tau0_p, tau0_m)

        # Pre-generate paired EDG-block bootstrap multinomial counts (n_boot x n_te_edgs)
        rng_b = np.random.default_rng(202677 + DOMAINS.index(target))
        boot_edg_counts = rng_b.multinomial(
            n_te_edgs, np.full(n_te_edgs, 1.0 / n_te_edgs), size=n_boot
        ).astype(np.float64)

        for n, mode, ms, ss in itertools.product(
            HIGH_BUDGETS, MODES, MODEL_SEEDS, SUPPORT_SEEDS
        ):
            folder = adaptation_root / f"{target}/n{n}/{mode}/ckpt{ms}_support{ss}_adapt{ms}"
            with np.load(folder / "predictions.npz") as z:
                te_logits = z["target_eval_logits"].astype(np.float64)
                te_scores = z["target_eval_scores"].astype(np.float64)
                te_y = z["target_eval_labels"].astype(np.int64)
            te_margin = te_logits[:, 1] - te_logits[:, 0]

            if len(te_y) != len(te_idx):
                raise ValueError(f"Unexpected test length on {folder}: {len(te_y)} vs {len(te_idx)}")

            # Group-level scores (mean over identical group members; use unbounded margin for tie-free ROC)
            g_score = np.bincount(te_inv, weights=te_margin, minlength=n_te_edgs) / mult_g
            g_y = (np.bincount(te_inv, weights=te_y, minlength=n_te_edgs) / mult_g >= 0.5).astype(
                np.int8
            )
            neg_g = g_y == 0
            pos_g = g_y == 1
            n_ben_rows = int((te_y == 0).sum())
            n_ben_edgs = int(neg_g.sum())

            # Point estimates using unbounded logit margin (identical ROC ordering, avoids 1.0 clipping ties)
            row_tprs, row_fps = _weighted_tpr_at_fpr_fast(
                g_score[neg_g], mult_g[neg_g], g_score[pos_g], mult_g[pos_g]
            )
            edg_tprs, edg_fps = _weighted_tpr_at_fpr_fast(
                g_score[neg_g],
                np.ones(n_ben_edgs, dtype=np.float64),
                g_score[pos_g],
                np.ones(int(pos_g.sum()), dtype=np.float64),
            )

            # Static pre-adaptation threshold transfer (for Full-FT comparison to re-selection)
            tau0_p, tau0_m = static_taus[ms]
            st_p = metrics_at_fixed_threshold(te_y, te_scores, tau0_p)
            st_m = metrics_at_fixed_threshold(te_y, te_margin, tau0_m)
            prow = pol.loc[(target, n, mode, ms, ss)]
            rq4_inputs.check_policy(prow, folder, te_y, te_scores, te_margin, 1.0 / mult_g[te_inv])

            # EDG-block bootstrap 95% CIs across all 480 N>=50 checkpoints (n_boot=5000)
            b_row = np.empty((n_boot, 3), dtype=np.float64)
            b_edg = np.empty((n_boot, 3), dtype=np.float64)
            sn_g, sp_g = g_score[neg_g], g_score[pos_g]
            mn_g, mp_g = mult_g[neg_g], mult_g[pos_g]
            ord_n = np.argsort(-sn_g, kind="mergesort")
            ord_p = np.argsort(sp_g, kind="mergesort")
            sn_desc = sn_g[ord_n]
            mn_desc = mn_g[ord_n]
            sp_asc = sp_g[ord_p]
            mp_asc = mp_g[ord_p]
            bc_neg = boot_edg_counts[:, neg_g][:, ord_n]
            bc_pos = boot_edg_counts[:, pos_g][:, ord_p]
            diffs_u = np.r_[True, sn_desc[1:] != sn_desc[:-1]]
            grp_starts = np.flatnonzero(diffs_u)
            u_sc = sn_desc[grp_starts]
            has_ties = len(grp_starts) != len(sn_desc)
            p_idx_ext = np.r_[np.searchsorted(sp_asc, u_sc, side="right"), 0]
            alphas_tup = (0.001, 0.01, 0.05)
            chunk = 500
            for s0 in range(0, n_boot, chunk):
                s1 = min(s0 + chunk, n_boot)
                B = s1 - s0
                r_idx = np.arange(B)
                for out_arr, wn_mat, wp_mat in (
                    (b_edg, bc_neg[s0:s1], bc_pos[s0:s1]),
                    (b_row, bc_neg[s0:s1] * mn_desc, bc_pos[s0:s1] * mp_asc),
                ):
                    u_wn = np.add.reduceat(wn_mat, grp_starts, axis=1) if has_ties else wn_mat
                    cum_wn = np.cumsum(u_wn, axis=1)
                    tot_n = cum_wn[:, -1:]
                    wp_suf = np.hstack(
                        [np.cumsum(wp_mat[:, ::-1], axis=1)[:, ::-1], np.zeros((B, 1), dtype=np.float64)]
                    )
                    tot_p = wp_suf[:, 0]
                    valid_bp = (tot_n[:, 0] > 0) & (tot_p > 0)
                    denom_p = np.where(tot_p > 0, tot_p, 1.0)
                    k_all = bootstrap_admissible_counts(cum_wn, alphas_tup, integral=True)
                    for a_i, k_idx in enumerate(k_all):
                        out_arr[s0:s1, a_i] = np.where(
                            valid_bp, wp_suf[r_idx, p_idx_ext[k_idx]] / denom_p, 0.0
                        )
            r_lo, r_hi = np.percentile(b_row, [2.5, 97.5], axis=0)
            g_lo, g_hi = np.percentile(b_edg, [2.5, 97.5], axis=0)
            r400_lo, r400_hi = np.percentile(b_row[:400], [2.5, 97.5], axis=0)
            g400_lo, g400_hi = np.percentile(b_edg[:400], [2.5, 97.5], axis=0)

            rows.append(
                dict(
                    target=target,
                    n_labeled=int(n),
                    mode=mode,
                    checkpoint_seed=int(ms),
                    support_seed=int(ss),
                    n_test_benign_rows=n_ben_rows,
                    n_test_benign_edgs=n_ben_edgs,
                    row_tpr_fpr001=row_tprs[0],
                    row_tpr_fpr01=row_tprs[1],
                    row_tpr_fpr05=row_tprs[2],
                    row_realized_fp_fpr001=int(round(row_fps[0])),
                    row_realized_fp_fpr01=int(round(row_fps[1])),
                    row_realized_fp_fpr05=int(round(row_fps[2])),
                    edg_tpr_fpr001=edg_tprs[0],
                    edg_tpr_fpr01=edg_tprs[1],
                    edg_tpr_fpr05=edg_tprs[2],
                    edg_realized_fp_fpr001=int(round(edg_fps[0])),
                    edg_realized_fp_fpr01=int(round(edg_fps[1])),
                    edg_realized_fp_fpr05=int(round(edg_fps[2])),
                    edg_cp95_upper_fpr001=clopper_pearson_upper_95(
                        int(round(edg_fps[0])), n_ben_edgs
                    ),
                    edg_cp95_upper_fpr01=clopper_pearson_upper_95(
                        int(round(edg_fps[1])), n_ben_edgs
                    ),
                    row_tpr_fpr001_ci_lo=float(r_lo[0]),
                    row_tpr_fpr001_ci_hi=float(r_hi[0]),
                    row_tpr_fpr01_ci_lo=float(r_lo[1]),
                    row_tpr_fpr01_ci_hi=float(r_hi[1]),
                    row_tpr_fpr05_ci_lo=float(r_lo[2]),
                    row_tpr_fpr05_ci_hi=float(r_hi[2]),
                    edg_tpr_fpr001_ci_lo=float(g_lo[0]),
                    edg_tpr_fpr001_ci_hi=float(g_hi[0]),
                    edg_tpr_fpr01_ci_lo=float(g_lo[1]),
                    edg_tpr_fpr01_ci_hi=float(g_hi[1]),
                    edg_tpr_fpr05_ci_lo=float(g_lo[2]),
                    edg_tpr_fpr05_ci_hi=float(g_hi[2]),
                    row_tpr_fpr001_ci400_lo=float(r400_lo[0]),
                    row_tpr_fpr001_ci400_hi=float(r400_hi[0]),
                    edg_tpr_fpr001_ci400_lo=float(g400_lo[0]),
                    edg_tpr_fpr001_ci400_hi=float(g400_hi[0]),
                    static_pre_adapt_prob_fpr=float(st_p["fpr"]),
                    static_pre_adapt_prob_tpr=float(st_p["tpr"]),
                    static_pre_adapt_logit_fpr=float(st_m["fpr"]),
                    static_pre_adapt_logit_tpr=float(st_m["tpr"]),
                    reselected_prob_fpr=float(prow["source_fpr"]),
                    reselected_prob_tpr=float(prow["source_tpr"]),
                    reselected_logit_fpr=float(prow["margin_fpr"]),
                    reselected_logit_tpr=float(prow["margin_tpr"]),
                )
            )
        print(f"RQ4 low-FPR 5000-boot uncertainty & static-vs-reselected {target}: completed", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "rq4_low_fpr_roc_uncertainty.csv", index=False)
    print("Wrote rq4_low_fpr_roc_uncertainty.csv", flush=True)
    return df


def derive_ton_val_edg_threshold_audit(
    data_dir: Path, adaptation_root: Path, out: Path,
    threshold_policies: Path = rq4_inputs.POLICIES,
) -> pd.DataFrame:
    """Audit row vs. EDG operational cutoffs and ToN's 19,819-row benign val EDG across 480 N>=50 runs."""
    pol = rq4_inputs.read_grid(threshold_policies, DOMAINS, HIGH_BUDGETS, MODES,
                               MODEL_SEEDS, SUPPORT_SEEDS)
    splits = {d: load_domain_split(data_dir, d) for d in DOMAINS}
    ys = {d: np.asarray(np.load(data_dir / f"{d}_y.npy"), dtype=np.int8) for d in DOMAINS}

    rows: list[dict] = []
    for target in DOMAINS:
        loader = LODODataLoader(data_dir=str(data_dir), target_domain=target, target_few_shot_n=0)
        loader.prepare()
        src_doms = list(loader.source_domains)

        # Deduplicate each source domain's benign validation split into unique EDG representatives + counts
        rep_X_parts, mult_parts, dom_parts, cal50_mask_parts = [], [], [], []
        hold_X_parts, hold_mult_parts = [], []
        for d in src_doms:
            v_idx = splits[d]["val_idx"]
            v_y = ys[d][v_idx]
            neg_mask = v_y == 0
            v_X_scaled = loader._val[d][0][neg_mask]
            v_gids = splits[d]["row_group_id"][v_idx[neg_mask]]
            _, first_pos, cnt = np.unique(v_gids, return_index=True, return_counts=True)
            rep_X_parts.append(np.ascontiguousarray(v_X_scaled[first_pos], dtype=np.float32))
            mult_parts.append(cnt.astype(np.float64))
            dom_parts.append(np.full(len(cnt), d, dtype=object))
            # Deterministic 50/50 EDG split within each source validation domain: odd-indexed EDGs reserved for calibration
            c50 = np.zeros(len(cnt), dtype=bool)
            c50[1::2] = True
            cal50_mask_parts.append(c50)

            # Strictly untouched 10% group-disjoint source holdout split (test_idx of source domains; zero HPO/early-stop reuse)
            s_te_idx = splits[d]["test_idx"]
            s_te_y = ys[d][s_te_idx]
            s_neg_mask = s_te_y == 0
            s_X_scaled = loader._test_in[d][0][s_neg_mask]
            s_gids = splits[d]["row_group_id"][s_te_idx[s_neg_mask]]
            _, s_first_pos, s_cnt = np.unique(s_gids, return_index=True, return_counts=True)
            hold_X_parts.append(np.ascontiguousarray(s_X_scaled[s_first_pos], dtype=np.float32))
            hold_mult_parts.append(s_cnt.astype(np.int64))

        rep_X = np.concatenate(rep_X_parts, axis=0)
        n_val_rep = len(rep_X)
        hold_rep_X = np.concatenate(hold_X_parts, axis=0)
        both_rep_X = np.concatenate([rep_X, hold_rep_X], axis=0)
        w_hold_i = np.concatenate(hold_mult_parts, axis=0)

        w_full = np.concatenate(mult_parts, axis=0)
        dom_arr = np.concatenate(dom_parts, axis=0)
        cal50_mask = np.concatenate(cal50_mask_parts, axis=0)
        is_ton = dom_arr == "ton"
        cal50_withton = cal50_mask | is_ton
        w_drop_ton = np.where(is_ton, 0.0, w_full)
        w_unit_ton = np.where(is_ton, 1.0, w_full)
        w_eq_edg = np.ones_like(w_full, dtype=np.float64)

        te_idx = np.sort(splits[target]["test_idx"])
        gids_te = splits[target]["row_group_id"][te_idx]
        u_gids, te_inv = np.unique(gids_te, return_inverse=True)
        n_te_edgs = len(u_gids)
        mult_te = np.bincount(te_inv, minlength=n_te_edgs).astype(np.float64)

        for n, mode, ms, ss in itertools.product(
            HIGH_BUDGETS, MODES, MODEL_SEEDS, SUPPORT_SEEDS
        ):
            folder = adaptation_root / f"{target}/n{n}/{mode}/ckpt{ms}_support{ss}_adapt{ms}"
            ckpt = torch.load(folder / "adapted_checkpoint.pt", map_location="cpu", weights_only=True)
            model = ERM(
                in_dim=int(ckpt["in_dim"]),
                n_classes=int(ckpt["n_classes"]),
                hparams=ckpt["hparams"],
                class_weights_per_domain={},
                device="cpu",
            )
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()

            both_logits_f32 = predict_logits_batched(model, both_rep_X, batch_size=16384, device="cpu")
            rep_logits_f32 = both_logits_f32[:n_val_rep]
            hold_logits_f32 = both_logits_f32[n_val_rep:]
            rep_prob = scores_from_logits(rep_logits_f32, temperature=1.0).astype(np.float64)
            rep_margin = rep_logits_f32[:, 1].astype(np.float64) - rep_logits_f32[:, 0].astype(
                np.float64
            )
            hold_prob = scores_from_logits(hold_logits_f32, temperature=1.0).astype(np.float64)
            hold_margin = hold_logits_f32[:, 1].astype(np.float64) - hold_logits_f32[:, 0].astype(
                np.float64
            )

            with np.load(folder / "predictions.npz") as z:
                te_logits = z["target_eval_logits"].astype(np.float64)
                te_scores = z["target_eval_scores"].astype(np.float64)
                te_y = z["target_eval_labels"].astype(np.int64)
            te_margin = te_logits[:, 1] - te_logits[:, 0]

            g_prob = np.bincount(te_inv, weights=te_scores, minlength=n_te_edgs) / mult_te
            g_margin = np.bincount(te_inv, weights=te_margin, minlength=n_te_edgs) / mult_te
            g_y = (np.bincount(te_inv, weights=te_y, minlength=n_te_edgs) / mult_te >= 0.5).astype(
                np.int64
            )

            prow = pol.loc[(target, n, mode, ms, ss)]
            rq4_inputs.check_policy(prow, folder, te_y, te_scores, te_margin, 1.0 / mult_te[te_inv])
            tau_pool_p = float(prow["source_cutoff"])
            tau_pool_m = float(prow["margin_cutoff"])

            # Use canonical select_threshold_at_max_fpr via integer-multiplicity expansion
            w_full_i = w_full.astype(np.int64)
            w_drop_i = w_drop_ton[~is_ton].astype(np.int64)
            w_unit_i = w_unit_ton.astype(np.int64)

            def _sel_canon(scores_u: np.ndarray, counts_i: np.ndarray | None = None) -> float:
                arr = scores_u if counts_i is None else np.repeat(scores_u, counts_i)
                return float(
                    select_threshold_at_max_fpr(
                        np.zeros(len(arr), dtype=np.int64), arr, 0.01
                    )["threshold"]
                )

            tau_cpu_p = _sel_canon(rep_prob, w_full_i)
            tau_cpu_m = _sel_canon(rep_margin, w_full_i)
            ev_cpu_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_cpu_p)
            ev_cpu_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_cpu_m)
            if abs(float(ev_cpu_m_row["fpr"]) - float(prow["margin_fpr"])) > 1e-12:
                raise ValueError(
                    f"CPU margin cutoff check failed on {folder}: {ev_cpu_m_row['fpr']} vs {prow['margin_fpr']}"
                )

            tau_drop_p = _sel_canon(rep_prob[~is_ton], w_drop_i)
            tau_drop_m = _sel_canon(rep_margin[~is_ton], w_drop_i)
            tau_unit_p = _sel_canon(rep_prob, w_unit_i)
            tau_unit_m = _sel_canon(rep_margin, w_unit_i)
            tau_eqg_p = _sel_canon(rep_prob, None)
            tau_eqg_m = _sel_canon(rep_margin, None)

            tau_hold_p = _sel_canon(hold_prob, w_hold_i)
            tau_hold_m = _sel_canon(hold_margin, w_hold_i)
            tau_hold_eqg_p = _sel_canon(hold_prob, None)
            tau_hold_eqg_m = _sel_canon(hold_margin, None)

            tau_c50_nt_p = _sel_canon(rep_prob[cal50_mask], w_full_i[cal50_mask])
            tau_c50_nt_m = _sel_canon(rep_margin[cal50_mask], w_full_i[cal50_mask])
            tau_c50_wt_p = _sel_canon(rep_prob[cal50_withton], w_full_i[cal50_withton])
            tau_c50_wt_m = _sel_canon(rep_margin[cal50_withton], w_full_i[cal50_withton])

            ev_pool_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_pool_p)
            ev_pool_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_pool_m)

            ev_drop_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_drop_p)
            ev_drop_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_drop_p)
            ev_drop_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_drop_m)
            ev_drop_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_drop_m)

            ev_unit_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_unit_p)
            ev_unit_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_unit_p)
            ev_unit_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_unit_m)
            ev_unit_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_unit_m)
            ev_eqg_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_eqg_p)
            ev_eqg_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_eqg_p)
            ev_eqg_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_eqg_m)
            ev_eqg_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_eqg_m)

            ev_hold_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_hold_p)
            ev_hold_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_hold_p)
            ev_hold_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_hold_m)
            ev_hold_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_hold_m)
            ev_hold_eqg_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_hold_eqg_p)
            ev_hold_eqg_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_hold_eqg_p)
            ev_hold_eqg_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_hold_eqg_m)
            ev_hold_eqg_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_hold_eqg_m)

            ev_c50_nt_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_c50_nt_p)
            ev_c50_nt_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_c50_nt_p)
            ev_c50_nt_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_c50_nt_m)
            ev_c50_nt_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_c50_nt_m)
            ev_c50_wt_p_row = metrics_at_fixed_threshold(te_y, te_scores, tau_c50_wt_p)
            ev_c50_wt_p_edg = metrics_at_fixed_threshold(g_y, g_prob, tau_c50_wt_p)
            ev_c50_wt_m_row = metrics_at_fixed_threshold(te_y, te_margin, tau_c50_wt_m)
            ev_c50_wt_m_edg = metrics_at_fixed_threshold(g_y, g_margin, tau_c50_wt_m)

            ton_p = float(rep_prob[is_ton][0]) if np.any(is_ton) else np.nan
            ton_m = float(rep_margin[is_ton][0]) if np.any(is_ton) else np.nan

            rows.append(
                dict(
                    target=target,
                    n_labeled=int(n),
                    mode=mode,
                    checkpoint_seed=int(ms),
                    support_seed=int(ss),
                    auroc_row=float(prow["published_row_auc"]),
                    auroc_group=float(prow["published_group_auc"]),
                    ton_benign_edg_prob=ton_p,
                    ton_benign_edg_logit=ton_m,
                    pooled_prob_cutoff=tau_pool_p,
                    pooled_prob_row_fpr=float(prow["source_fpr"]),
                    pooled_prob_row_tpr=float(prow["source_tpr"]),
                    pooled_prob_edg_fpr=float(ev_pool_p_edg["fpr"]),
                    pooled_prob_edg_tpr=float(ev_pool_p_edg["tpr"]),
                    cpu_pooled_prob_cutoff=tau_cpu_p,
                    cpu_pooled_prob_row_fpr=float(ev_cpu_p_row["fpr"]),
                    cpu_pooled_prob_row_tpr=float(ev_cpu_p_row["tpr"]),
                    pooled_logit_cutoff=tau_pool_m,
                    pooled_logit_row_fpr=float(prow["margin_fpr"]),
                    pooled_logit_row_tpr=float(prow["margin_tpr"]),
                    pooled_logit_edg_fpr=float(ev_pool_m_edg["fpr"]),
                    pooled_logit_edg_tpr=float(ev_pool_m_edg["tpr"]),
                    drop_ton_prob_cutoff=tau_drop_p,
                    drop_ton_prob_row_fpr=float(ev_drop_p_row["fpr"]),
                    drop_ton_prob_row_tpr=float(ev_drop_p_row["tpr"]),
                    drop_ton_prob_edg_fpr=float(ev_drop_p_edg["fpr"]),
                    drop_ton_prob_edg_tpr=float(ev_drop_p_edg["tpr"]),
                    drop_ton_logit_cutoff=tau_drop_m,
                    drop_ton_logit_row_fpr=float(ev_drop_m_row["fpr"]),
                    drop_ton_logit_row_tpr=float(ev_drop_m_row["tpr"]),
                    drop_ton_logit_edg_fpr=float(ev_drop_m_edg["fpr"]),
                    drop_ton_logit_edg_tpr=float(ev_drop_m_edg["tpr"]),
                    unit_ton_prob_cutoff=tau_unit_p,
                    unit_ton_prob_row_fpr=float(ev_unit_p_row["fpr"]),
                    unit_ton_prob_row_tpr=float(ev_unit_p_row["tpr"]),
                    unit_ton_prob_edg_fpr=float(ev_unit_p_edg["fpr"]),
                    unit_ton_prob_edg_tpr=float(ev_unit_p_edg["tpr"]),
                    unit_ton_logit_cutoff=tau_unit_m,
                    unit_ton_logit_row_fpr=float(ev_unit_m_row["fpr"]),
                    unit_ton_logit_row_tpr=float(ev_unit_m_row["tpr"]),
                    unit_ton_logit_edg_fpr=float(ev_unit_m_edg["fpr"]),
                    unit_ton_logit_edg_tpr=float(ev_unit_m_edg["tpr"]),
                    eq_edg_prob_cutoff=tau_eqg_p,
                    eq_edg_prob_row_fpr=float(ev_eqg_p_row["fpr"]),
                    eq_edg_prob_row_tpr=float(ev_eqg_p_row["tpr"]),
                    eq_edg_prob_edg_fpr=float(ev_eqg_p_edg["fpr"]),
                    eq_edg_prob_edg_tpr=float(ev_eqg_p_edg["tpr"]),
                    eq_edg_logit_cutoff=tau_eqg_m,
                    eq_edg_logit_row_fpr=float(ev_eqg_m_row["fpr"]),
                    eq_edg_logit_row_tpr=float(ev_eqg_m_row["tpr"]),
                    eq_edg_logit_edg_fpr=float(ev_eqg_m_edg["fpr"]),
                    eq_edg_logit_edg_tpr=float(ev_eqg_m_edg["tpr"]),
                    holdout_src_prob_cutoff=tau_hold_p,
                    holdout_src_prob_row_fpr=float(ev_hold_p_row["fpr"]),
                    holdout_src_prob_row_tpr=float(ev_hold_p_row["tpr"]),
                    holdout_src_prob_edg_fpr=float(ev_hold_p_edg["fpr"]),
                    holdout_src_prob_edg_tpr=float(ev_hold_p_edg["tpr"]),
                    holdout_src_logit_cutoff=tau_hold_m,
                    holdout_src_logit_row_fpr=float(ev_hold_m_row["fpr"]),
                    holdout_src_logit_row_tpr=float(ev_hold_m_row["tpr"]),
                    holdout_src_logit_edg_fpr=float(ev_hold_m_edg["fpr"]),
                    holdout_src_logit_edg_tpr=float(ev_hold_m_edg["tpr"]),
                    holdout_eq_edg_prob_row_fpr=float(ev_hold_eqg_p_row["fpr"]),
                    holdout_eq_edg_prob_row_tpr=float(ev_hold_eqg_p_row["tpr"]),
                    holdout_eq_edg_prob_edg_fpr=float(ev_hold_eqg_p_edg["fpr"]),
                    holdout_eq_edg_prob_edg_tpr=float(ev_hold_eqg_p_edg["tpr"]),
                    holdout_eq_edg_logit_row_fpr=float(ev_hold_eqg_m_row["fpr"]),
                    holdout_eq_edg_logit_row_tpr=float(ev_hold_eqg_m_row["tpr"]),
                    holdout_eq_edg_logit_edg_fpr=float(ev_hold_eqg_m_edg["fpr"]),
                    holdout_eq_edg_logit_edg_tpr=float(ev_hold_eqg_m_edg["tpr"]),
                    val_cal50_noton_prob_row_fpr=float(ev_c50_nt_p_row["fpr"]),
                    val_cal50_noton_prob_row_tpr=float(ev_c50_nt_p_row["tpr"]),
                    val_cal50_noton_prob_edg_fpr=float(ev_c50_nt_p_edg["fpr"]),
                    val_cal50_noton_prob_edg_tpr=float(ev_c50_nt_p_edg["tpr"]),
                    val_cal50_noton_logit_row_fpr=float(ev_c50_nt_m_row["fpr"]),
                    val_cal50_noton_logit_row_tpr=float(ev_c50_nt_m_row["tpr"]),
                    val_cal50_noton_logit_edg_fpr=float(ev_c50_nt_m_edg["fpr"]),
                    val_cal50_noton_logit_edg_tpr=float(ev_c50_nt_m_edg["tpr"]),
                    val_cal50_withton_prob_row_fpr=float(ev_c50_wt_p_row["fpr"]),
                    val_cal50_withton_prob_row_tpr=float(ev_c50_wt_p_row["tpr"]),
                    val_cal50_withton_prob_edg_fpr=float(ev_c50_wt_p_edg["fpr"]),
                    val_cal50_withton_prob_edg_tpr=float(ev_c50_wt_p_edg["tpr"]),
                    val_cal50_withton_logit_row_fpr=float(ev_c50_wt_m_row["fpr"]),
                    val_cal50_withton_logit_row_tpr=float(ev_c50_wt_m_row["tpr"]),
                    val_cal50_withton_logit_edg_fpr=float(ev_c50_wt_m_edg["fpr"]),
                    val_cal50_withton_logit_edg_tpr=float(ev_c50_wt_m_edg["tpr"]),
                )
            )
        print(f"ToN giant-EDG & EDG-level threshold audit {target}: completed", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "ton_val_edg_threshold_audit.csv", index=False)
    print("Wrote ton_val_edg_threshold_audit.csv", flush=True)
    return df


def _canonical_hp_key(hp: dict) -> tuple:
    ignore = {"hp_id", "batch_size", "hidden", "feat_dim", "disc_hidden", "boda_warmup_iters", "boda_min_samples"}
    return tuple(sorted((k, round(float(v), 10) if isinstance(v, (int, float)) else str(v))
                        for k, v in hp.items() if k not in ignore))


@torch.no_grad()
def _fast_probs(algorithm, X_t: torch.Tensor, batch_size: int = 16384) -> np.ndarray:
    algorithm.eval()
    parts = []
    for i in range(0, len(X_t), batch_size):
        logits = algorithm.predict(X_t[i : i + batch_size])
        parts.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(parts, axis=0)


class _SimpleTrainDS:
    def __init__(self, X: torch.Tensor, y: torch.Tensor, domain_label: int):
        self.X = X
        self.y = y
        self.domain_label = domain_label
        self.attack_family = None

    def __len__(self) -> int:
        return int(len(self.y))


_WORKER_BUNDLES: dict[str, dict] = {}


def _prepare_target_mmap_bundle(target: str, data_dir: Path, cache_dir: Path) -> Path:
    prep_dir = cache_dir / f"_prep_{target}"
    ready_file = prep_dir / "ready.json"
    if ready_file.is_file():
        return prep_dir
    prep_dir.mkdir(parents=True, exist_ok=True)
    loader = LODODataLoader(data_dir=str(data_dir), target_domain=target, target_few_shot_n=0)
    loader.prepare()
    train_ds = loader.get_train_datasets(include_attack_family=False)
    for i, ds in enumerate(train_ds):
        np.save(prep_dir / f"train_X_{i}.npy", np.ascontiguousarray(ds.X.numpy(), dtype=np.float32))
        np.save(prep_dir / f"train_y_{i}.npy", np.ascontiguousarray(ds.y.numpy(), dtype=np.int64))
    val_per_dom = loader.get_source_val_per_domain()
    val_raw = loader.get_source_val_unscaled(per_domain=True)
    for i, dom in enumerate(loader.source_domains):
        np.save(prep_dir / f"val_X_{i}.npy", np.ascontiguousarray(val_per_dom[dom][0], dtype=np.float32))
        np.save(prep_dir / f"val_y_{i}.npy", np.ascontiguousarray(val_per_dom[dom][1], dtype=np.int64))
        np.save(
            prep_dir / f"val_uw_{i}.npy",
            np.ascontiguousarray(unique_row_weights(val_raw[dom][0]), dtype=np.float64),
        )
    X_in_np, y_in = loader.get_in_domain_eval()
    np.save(prep_dir / "X_in.npy", np.ascontiguousarray(X_in_np, dtype=np.float32))
    np.save(prep_dir / "y_in.npy", np.ascontiguousarray(y_in, dtype=np.int64))
    X_cr_np, y_cr = loader.get_cross_domain_eval_excluding_few_shot()
    cr_uw = unique_row_weights(loader.get_cross_domain_eval_unscaled_excluding_few_shot()[0])
    np.save(prep_dir / "X_cr.npy", np.ascontiguousarray(X_cr_np, dtype=np.float32))
    np.save(prep_dir / "y_cr.npy", np.ascontiguousarray(y_cr, dtype=np.int64))
    np.save(prep_dir / "cr_uw.npy", np.ascontiguousarray(cr_uw, dtype=np.float64))
    ready_file.write_text(
        json.dumps({"target": target, "n_features": int(loader.n_features), "n_sources": len(train_ds)}) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared mmap bundle for {target} at {prep_dir}", flush=True)
    return prep_dir


def _init_hpo_worker(prep_map: dict[str, str]) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["KMP_BLOCKTIME"] = "0"
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    global _WORKER_BUNDLES
    _WORKER_BUNDLES = {}
    for target, pdir_str in prep_map.items():
        pdir = Path(pdir_str)
        meta = json.loads((pdir / "ready.json").read_text(encoding="utf-8"))
        n_src = int(meta["n_sources"])
        train_datasets = [
            _SimpleTrainDS(
                torch.from_numpy(np.load(pdir / f"train_X_{i}.npy", mmap_mode="r")),
                torch.from_numpy(np.load(pdir / f"train_y_{i}.npy", mmap_mode="r")),
                i,
            )
            for i in range(n_src)
        ]
        val_tensors = [
            (
                torch.from_numpy(np.load(pdir / f"val_X_{i}.npy", mmap_mode="r")),
                np.asarray(np.load(pdir / f"val_y_{i}.npy", mmap_mode="r")),
                np.asarray(np.load(pdir / f"val_uw_{i}.npy", mmap_mode="r")),
            )
            for i in range(n_src)
        ]
        _WORKER_BUNDLES[target] = dict(
            n_features=int(meta["n_features"]),
            train_datasets=train_datasets,
            val_tensors=val_tensors,
            X_in_t=torch.from_numpy(np.load(pdir / "X_in.npy", mmap_mode="r")),
            y_in=np.asarray(np.load(pdir / "y_in.npy", mmap_mode="r")),
            X_cr_t=torch.from_numpy(np.load(pdir / "X_cr.npy", mmap_mode="r")),
            y_cr=np.asarray(np.load(pdir / "y_cr.npy", mmap_mode="r")),
            cr_uw=np.asarray(np.load(pdir / "cr_uw.npy", mmap_mode="r")),
        )


def _train_cached_stage3_run(
    bundle: dict,
    method: str,
    target: str,
    hparams: dict,
    seed: int,
    max_epochs: int = 50,
    patience: int = 10,
) -> dict:
    """Exact Stage-3 training & val_auroc_macro selection without redundant per-epoch ROC/PR sorts."""
    t_start = time.time()
    seed_everything(seed)

    train_datasets = bundle["train_datasets"]
    val_tensors = bundle["val_tensors"]
    runtime_hparams = dict(hparams)
    batch_size = int(runtime_hparams.get("batch_size", 4096))
    domain_balanced = needs_domain_balanced_batch(method)
    n_dom = len(train_datasets)
    if domain_balanced and batch_size % n_dom != 0:
        batch_size = max(n_dom, (batch_size // n_dom) * n_dom)
        runtime_hparams["batch_size"] = batch_size

    train_loader = GPUResidentBatchIterator(
        train_datasets,
        batch_size=batch_size,
        domain_balanced=domain_balanced,
        device="cpu",
        seed=seed,
    )
    class_weights_per_domain = {
        i: get_class_weights(ds.y.numpy(), clip_max=20.0, device="cpu")
        for i, ds in enumerate(train_datasets)
    }
    AlgoCls = get_algorithm_class(method)
    algorithm = AlgoCls(
        in_dim=bundle["n_features"],
        n_classes=2,
        hparams=runtime_hparams,
        class_weights_per_domain=class_weights_per_domain,
        device="cpu",
    )
    if hasattr(algorithm, "set_total_steps"):
        algorithm.set_total_steps(max_epochs * len(train_loader))

    best_val = -float("inf")
    best_epoch = -1
    best_state = None
    pat = 0
    for epoch in range(1, max_epochs + 1):
        algorithm.train()
        for batch in train_loader:
            algorithm.update(batch)
        vs = float(
            np.mean([roc_auc_score(yv, _fast_probs(algorithm, xv_t)) for xv_t, yv, _ in val_tensors])
        )
        if vs > best_val:
            best_val = vs
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in algorithm.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= patience:
                break

    if best_state is not None:
        algorithm.load_state_dict(best_state)

    val_aucs, val_u_aucs = [], []
    for xv_t, yv, uw_v in val_tensors:
        pv = _fast_probs(algorithm, xv_t)
        val_aucs.append(float(roc_auc_score(yv, pv)))
        val_u_aucs.append(float(roc_auc_score(yv, pv, sample_weight=uw_v)))
    p_in = _fast_probs(algorithm, bundle["X_in_t"])
    p_cr = _fast_probs(algorithm, bundle["X_cr_t"])
    return dict(
        method=method,
        target=target,
        seed=int(seed),
        hparams=hparams,
        best_epoch=int(best_epoch),
        train_time_sec=round(time.time() - t_start, 2),
        val_auroc_macro=float(np.mean(val_aucs)),
        val_unique_auroc_macro=float(np.mean(val_u_aucs)),
        in_auroc=float(roc_auc_score(bundle["y_in"], p_in)),
        cross_auroc=float(roc_auc_score(bundle["y_cr"], p_cr)),
        cross_unique_auroc=float(roc_auc_score(bundle["y_cr"], p_cr, sample_weight=bundle["cr_uw"])),
    )


def _run_one_hpo_task(task: dict) -> dict:
    cfile = Path(task["cache_file"])
    if cfile.is_file():
        return json.loads(cfile.read_text(encoding="utf-8"))
    with threadpool_limits(limits=2):
        res = _train_cached_stage3_run(
            _WORKER_BUNDLES[task["target"]],
            task["method"],
            task["target"],
            task["hparams"],
            task["seed"],
        )
    rec = dict(task["meta"])
    rec.update(res)
    tmp = cfile.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, cfile)
    return rec


def derive_dg_hpo_sensitivity(
    data_dir: Path, stage3_root: Path, out: Path, run_hpo20: bool = True, workers: int = 4
) -> pd.DataFrame:
    cache_dir = out / "hpo20_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if run_hpo20:
        pending_cells = [
            (t, m)
            for t, m in HPO20_CELLS
            if not (cache_dir / f"summary_{m}_{t}.json").is_file()
        ]
        if pending_cells:
            needed_targets = sorted({t for t, _ in pending_cells})
            prep_map = {
                t: str(_prepare_target_mmap_bundle(t, data_dir, cache_dir)) for t in needed_targets
            }

            # Collect all uncached single-trial (seed 42) search runs across pending cells
            arch_lookup: dict[tuple[str, str], dict[tuple, dict[int, dict]]] = {}
            configs_lookup: dict[tuple[str, str], list[tuple[int, dict]]] = {}
            search_tasks: list[dict] = []

            for t, m in pending_cells:
                arch_dir = stage3_root / f"{m}_{t}/search"
                abk: dict[tuple, dict[int, dict]] = {}
                for h in range(8):
                    s42 = json.loads((arch_dir / f"hp{h}_seed42.json").read_text(encoding="utf-8"))
                    s123 = json.loads((arch_dir / f"hp{h}_seed123.json").read_text(encoding="utf-8"))
                    abk[_canonical_hp_key(s42["hparams"])] = {42: s42, 123: s123}
                arch_lookup[(t, m)] = abk
                cfgs20 = sample_hp_configs(m, t, n=20)
                configs_lookup[(t, m)] = cfgs20
                for hp_id, hp in cfgs20:
                    key = _canonical_hp_key(hp)
                    if key in abk:
                        continue
                    cfile = cache_dir / f"{m}_{t}_hp{hp_id}_seed{HPO20_TRIAL_SEED}.json"
                    if not cfile.is_file():
                        search_tasks.append(
                            dict(
                                target=t,
                                method=m,
                                hparams=hp,
                                seed=HPO20_TRIAL_SEED,
                                cache_file=str(cfile),
                                meta={"source": "cpu_hpo20", "hp_id": hp_id},
                            )
                        )

            print(
                f"Launching {len(search_tasks)} uncached HPO20 (seed={HPO20_TRIAL_SEED}) runs across {workers} workers...",
                flush=True,
            )
            with ProcessPoolExecutor(
                max_workers=workers, initializer=_init_hpo_worker, initargs=(prep_map,)
            ) as ex:
                if search_tasks:
                    futs = [ex.submit(_run_one_hpo_task, tsk) for tsk in search_tasks]
                    done_cnt = 0
                    for fut in as_completed(futs):
                        rec = fut.result()
                        done_cnt += 1
                        print(
                            f"[{done_cnt}/{len(search_tasks)}] {rec['method']}/{rec['target']} "
                            f"hp{rec['hp_id']} seed{rec['seed']} ep={rec['best_epoch']} "
                            f"({rec['train_time_sec']}s) val={rec['val_auroc_macro']:.4f} "
                            f"grp={rec['cross_unique_auroc']:.4f}",
                            flush=True,
                        )

                # Evaluate all 20 HPs symmetrically on HPO20_TRIAL_SEED (42) and run 3 final seeds if winner changes
                final_tasks: list[dict] = []
                cell_hp_means: dict[tuple[str, str], tuple[list[dict], dict, tuple]] = {}
                for t, m in pending_cells:
                    abk = arch_lookup[(t, m)]
                    hp_means = []
                    for hp_id, hp in configs_lookup[(t, m)]:
                        key = _canonical_hp_key(hp)
                        if key in abk and HPO20_TRIAL_SEED in abk[key]:
                            r = abk[key][HPO20_TRIAL_SEED]
                            rec = dict(
                                val_auroc_macro=float(r["val_auroc_macro"]),
                                in_auroc=float(r["in_auroc"]),
                                cross_auroc=float(r["cross_auroc"]),
                                cross_unique_auroc=float(r["cross_unique_auroc"]),
                            )
                        else:
                            cfile = cache_dir / f"{m}_{t}_hp{hp_id}_seed{HPO20_TRIAL_SEED}.json"
                            rec = json.loads(cfile.read_text(encoding="utf-8"))
                        hp_means.append(
                            dict(
                                hp_id=hp_id,
                                key=key,
                                hparams=hp,
                                is_in_8=(key in abk),
                                val_auroc_macro=float(rec["val_auroc_macro"]),
                                in_auroc=float(rec["in_auroc"]),
                                cross_auroc=float(rec["cross_auroc"]),
                                cross_unique_auroc=float(rec["cross_unique_auroc"]),
                            )
                        )
                    winner20 = sorted(hp_means, key=lambda r: (-r["val_auroc_macro"], r["hp_id"]))[0]
                    best8_hp = json.loads(
                        (stage3_root / f"{m}_{t}/final/best_hp.json").read_text(encoding="utf-8")
                    )
                    winner8_key = _canonical_hp_key(best8_hp["hparams"])
                    cell_hp_means[(t, m)] = (hp_means, winner20, winner8_key)
                    if winner20["key"] != winner8_key:
                        for fs in MODEL_SEEDS:
                            ffile = cache_dir / f"{m}_{t}_final20_seed{fs}.json"
                            need = True
                            if ffile.is_file():
                                frec = json.loads(ffile.read_text(encoding="utf-8"))
                                if _canonical_hp_key(frec["hparams"]) == winner20["key"]:
                                    need = False
                            if need:
                                final_tasks.append(
                                    dict(
                                        target=t,
                                        method=m,
                                        hparams=winner20["hparams"],
                                        seed=fs,
                                        cache_file=str(ffile),
                                        meta={
                                            "source": "cpu_hpo20_final",
                                            "winner_hp_id": winner20["hp_id"],
                                        },
                                    )
                                )

                if final_tasks:
                    print(f"Running {len(final_tasks)} final-seed evaluations for changed winners...", flush=True)
                    futs_f = [ex.submit(_run_one_hpo_task, tsk) for tsk in final_tasks]
                    for fut in as_completed(futs_f):
                        rec = fut.result()
                        print(
                            f"[FINAL] {rec['method']}/{rec['target']} seed{rec['seed']}: "
                            f"grp={rec['cross_unique_auroc']:.4f}",
                            flush=True,
                        )

            for t, m in pending_cells:
                hp_means, winner20, winner8_key = cell_hp_means[(t, m)]
                if winner20["key"] == winner8_key:
                    final_recs = [
                        json.loads(
                            (stage3_root / f"{m}_{t}/final/seed{fs}.json").read_text(encoding="utf-8")
                        )
                        for fs in MODEL_SEEDS
                    ]
                else:
                    final_recs = [
                        json.loads(
                            (cache_dir / f"{m}_{t}_final20_seed{fs}.json").read_text(encoding="utf-8")
                        )
                        for fs in MODEL_SEEDS
                    ]
                summary_payload = dict(
                    method=m,
                    target=t,
                    winner_changed=bool(winner20["key"] != winner8_key),
                    winner20_hp_id=int(winner20["hp_id"]),
                    winner20_val_auroc=float(winner20["val_auroc_macro"]),
                    final20_in_auroc=float(np.mean([r["in_auroc"] for r in final_recs])),
                    final20_cross_auroc=float(np.mean([r["cross_auroc"] for r in final_recs])),
                    final20_cross_unique_auroc=float(
                        np.mean([r["cross_unique_auroc"] for r in final_recs])
                    ),
                    hpo20_n_below_05=int(sum(r["cross_unique_auroc"] < 0.5 for r in hp_means)),
                    hpo20_min_group_auroc=float(min(r["cross_unique_auroc"] for r in hp_means)),
                    hpo20_median_group_auroc=float(
                        np.median([r["cross_unique_auroc"] for r in hp_means])
                    ),
                    hpo20_oracle_max_group_auroc=float(
                        max(r["cross_unique_auroc"] for r in hp_means)
                    ),
                    hp_means=hp_means,
                )
                (cache_dir / f"summary_{m}_{t}.json").write_text(
                    json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"Saved summary_{m}_{t}.json: changed={summary_payload['winner_changed']} "
                    f"final20_grp={summary_payload['final20_cross_unique_auroc']:.4f}",
                    flush=True,
                )

    rows: list[dict] = []
    for target in DOMAINS:
        for method in METHODS:
            cell_dir = stage3_root / f"{method}_{target}"
            hp8 = []
            for h in range(8):
                s42 = json.loads((cell_dir / f"search/hp{h}_seed42.json").read_text(encoding="utf-8"))
                s123 = json.loads((cell_dir / f"search/hp{h}_seed123.json").read_text(encoding="utf-8"))
                hp8.append(
                    dict(
                        hp_id=h,
                        val_auroc=0.5 * (s42["val_auroc_macro"] + s123["val_auroc_macro"]),
                        row_auroc=0.5 * (s42["cross_auroc"] + s123["cross_auroc"]),
                        grp_auroc=0.5 * (s42["cross_unique_auroc"] + s123["cross_unique_auroc"]),
                    )
                )
            fin8 = [
                json.loads((cell_dir / f"final/seed{fs}.json").read_text(encoding="utf-8"))
                for fs in MODEL_SEEDS
            ]
            vals8 = [x["val_auroc"] for x in hp8]
            grps8 = [x["grp_auroc"] for x in hp8]
            rho8 = float(spearmanr(vals8, grps8).statistic) if len(set(vals8)) > 1 else 0.0

            row = dict(
                method=method,
                target=target,
                hpo8_val_min=float(min(vals8)),
                hpo8_val_max=float(max(vals8)),
                hpo8_spearman_val_vs_target_group=rho8,
                hpo8_n_below_05=int(sum(g < 0.5 for g in grps8)),
                hpo8_min_group_auroc=float(min(grps8)),
                hpo8_median_group_auroc=float(np.median(grps8)),
                hpo8_oracle_max_group_auroc=float(max(grps8)),
                final8_source_row_auroc=float(np.mean([r["in_auroc"] for r in fin8])),
                final8_target_row_auroc=float(np.mean([r["cross_auroc"] for r in fin8])),
                final8_target_group_auroc=float(np.mean([r["cross_unique_auroc"] for r in fin8])),
                has_hpo20=False,
                hpo20_winner_changed=np.nan,
                hpo20_n_below_05=np.nan,
                hpo20_min_group_auroc=np.nan,
                hpo20_median_group_auroc=np.nan,
                hpo20_oracle_max_group_auroc=np.nan,
                final20_source_row_auroc=np.nan,
                final20_target_row_auroc=np.nan,
                final20_target_group_auroc=np.nan,
            )
            spath = cache_dir / f"summary_{method}_{target}.json"
            if (target, method) in HPO20_CELLS and spath.is_file():
                s20 = json.loads(spath.read_text(encoding="utf-8"))
                row.update(
                    has_hpo20=True,
                    hpo20_winner_changed=bool(s20["winner_changed"]),
                    hpo20_n_below_05=int(s20["hpo20_n_below_05"]),
                    hpo20_min_group_auroc=float(s20["hpo20_min_group_auroc"]),
                    hpo20_median_group_auroc=float(s20["hpo20_median_group_auroc"]),
                    hpo20_oracle_max_group_auroc=float(s20["hpo20_oracle_max_group_auroc"]),
                    final20_source_row_auroc=float(s20["final20_in_auroc"]),
                    final20_target_row_auroc=float(s20["final20_cross_auroc"]),
                    final20_target_group_auroc=float(s20["final20_cross_unique_auroc"]),
                )
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out / "dg_hpo20_sensitivity.csv", index=False)
    print("Wrote dg_hpo20_sensitivity.csv", flush=True)
    return df


def derive_stage3_hpo_search_448(stage3_root: Path, out: Path) -> pd.DataFrame:
    """Export compact per-configuration, per-search-seed 448-run Stage-3 HPO records."""
    rows: list[dict] = []
    for method in METHODS:
        for target in DOMAINS:
            cell_dir = stage3_root / f"{method}_{target}"
            for h in range(8):
                for s_seed in SEARCH_SEEDS:
                    rec = json.loads(
                        (cell_dir / f"search/hp{h}_seed{s_seed}.json").read_text(encoding="utf-8")
                    )
                    rows.append(
                        dict(
                            method=method,
                            target=target,
                            hp_id=int(h),
                            search_seed=int(s_seed),
                            best_epoch=int(rec.get("best_epoch", -1)),
                            val_auroc_macro=float(rec["val_auroc_macro"]),
                            val_unique_auroc_macro=float(rec["val_unique_auroc_macro"]),
                            cross_auroc=float(rec["cross_auroc"]),
                            cross_unique_auroc=float(rec["cross_unique_auroc"]),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(out / "stage3_hpo_search_448.csv", index=False)
    print("Wrote stage3_hpo_search_448.csv", flush=True)
    return df


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--stage3-root", type=Path, default=None)
    p.add_argument("--adaptation-root", type=Path, default=None)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "RESULTS/reruns/calibration_controls",
    )
    p.add_argument("--fast-only", action="store_true", help="Run only the fast deterministic tables.")
    p.add_argument("--hpo20-only", action="store_true", help="Run only the 20-config DG HPO expansion.")
    p.add_argument("--hpo448-only", action="store_true", help="Export only stage3_hpo_search_448.csv.")
    p.add_argument("--ton-edg-only", action="store_true", help="Run only ton_val_edg_threshold_audit.csv.")
    p.add_argument("--low-fpr-only", action="store_true", help="Run only rq4_low_fpr_roc_uncertainty.csv.")
    p.add_argument("--threshold-policies", type=Path, default=rq4_inputs.POLICIES,
                   help="Threshold-policy rows for the adaptation runs being analyzed.")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    data_dir, stage3_root, adaptation_root = resolve_paths(
        args.data_dir, args.stage3_root, args.adaptation_root
    )
    out = output_directory(args.output_dir)

    data_inputs = [(data_dir, "*.npy"), (data_dir / "splits", "*_split.npz")]
    run_inputs = [(adaptation_root, "*/*/*/*/result.json"), (adaptation_root, "*/*/*/*/predictions.npz")]

    def low_fpr():
        rq4_inputs.run_with_policy(
            out / "rq4_low_fpr_roc_uncertainty.csv", args.threshold_policies,
            data_inputs + run_inputs + [(stage3_root, "erm_*/final/seed*_artifacts/source_val_*.npy")],
            args.skip_existing, lambda: derive_rq4_low_fpr_uncertainty(
                data_dir, stage3_root, adaptation_root, out, threshold_policies=args.threshold_policies))

    def ton_controls():
        rq4_inputs.run_with_policy(
            out / "ton_val_edg_threshold_audit.csv", args.threshold_policies,
            data_inputs + run_inputs + [(adaptation_root, "*/*/*/*/adapted_checkpoint.pt")],
            args.skip_existing, lambda: derive_ton_val_edg_threshold_audit(
                data_dir, adaptation_root, out, threshold_policies=args.threshold_policies))

    if args.hpo448_only:
        derive_stage3_hpo_search_448(stage3_root, out)
        return 0
    if args.ton_edg_only:
        ton_controls()
        return 0
    if args.low_fpr_only:
        low_fpr()
        return 0

    if not args.hpo20_only:
        if not (args.skip_existing and (out / "split_prevalence_and_benign_budget.csv").is_file()):
            derive_split_prevalence_and_benign_budget(data_dir, out)
        if not (args.skip_existing and (out / "coarse_blind_and_test_split_audit.csv").is_file()):
            derive_coarse_blind_and_test_split(data_dir, stage3_root, out)
        low_fpr()
        ton_controls()
        if not (args.skip_existing and (out / "stage3_hpo_search_448.csv").is_file()):
            derive_stage3_hpo_search_448(stage3_root, out)
    if not (args.skip_existing and (out / "dg_hpo20_sensitivity.csv").is_file()):
        if args.fast_only:
            derive_dg_hpo_sensitivity(data_dir, stage3_root, out, run_hpo20=False)
        else:
            derive_dg_hpo_sensitivity(data_dir, stage3_root, out, run_hpo20=True, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
