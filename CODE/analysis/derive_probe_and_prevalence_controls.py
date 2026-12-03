"""Derive deterministic CPU probe, prevalence-sweep, and sampling-control tables.

Generates five read-only CSVs from archived splits, frozen Stage-3 checkpoints,
and processed NFv2 feature arrays without retraining any neural networks:
  1. qtransport_12seed_complete.csv (288 rows: all 9 primary v2 seeds plus 3
     additional standard integer v2 seeds 101, 202, 303 across 4 targets x 6 arms,
     all evaluated under the identical final uncapped v2 implementation).
  2. qtransport_prevalence_sweep.csv (252 rows: within-domain controlled target
     training attack-prevalence sweep pi_train in {0.01,0.05,0.10,0.25,0.50,0.75}
     plus full empirical train_idx across 4 targets x 9 seeds, holding P_t(X|Y),
     frozen 117-D source experts, and fixed target test sets strictly constant).
  3. within_checkpoint_head_vs_hidden.csv (1,260 rows: matched within-checkpoint
     1-D scalar classification head vs. 64-D penultimate layer across all 84
     Stage-3 checkpoints [7 DG methods x 4 targets x 3 seeds 2026-2028] and
     15 support conditions [N in {20,50,100} x 5 support seeds]).
  4. staircase_25seed_and_passive.csv (900 rows: 25 independent support seeds x
     4 targets x 3 budgets x 3 sampling regimes [balanced, uniform_group,
     row_arrival], with empirical raw-flow screening counts and single-class rates).
  5. rq1_fishr_and_auprc_audit.csv (84 rows: all Stage-3 runs with optimization
     stopping step, regularization activation flag, and row/group AUPRC).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "CODE/common")]

from nidsbed.algorithms.erm import ERM
from nidsbed.data_utils import load_domain_split, unique_row_weights
from nidsbed.datasets import (
    FEW_SHOT_POLICY_GROUP_NESTED,
    FEW_SHOT_POLICY_GROUP_RANDOM_NESTED,
    LODODataLoader,
    build_group_nested_few_shot_split,
    build_train_loader,
)
from CODE.analysis.output_paths import output_directory
from CODE.experiment_low_label.run_matched_expert_control import (
    fit_native,
    native_views,
)
from CODE.experiment_low_label.run_qtransport_fair_cpu_v2 import (
    DEFAULT_SEEDS as PRIMARY_Q_SEEDS,
    fit_lr as q_fit_lr,
    fit_zi_edges,
    metrics as q_metrics,
    transform_zi,
)

DOMAINS = ("unsw", "cic", "bot", "ton")
METHODS = ("erm", "dann", "coral", "groupdro", "irm", "fishr", "boda")
MODEL_SEEDS = (2026, 2027, 2028)
SUPPORT_SEEDS_5 = (11, 23, 37, 53, 71)
SUPPORT_SEEDS_25 = SUPPORT_SEEDS_5 + tuple(101 + 7 * k for k in range(20))
EXPANSION_V2_SEEDS = (101, 202, 303)
ALL_12_Q_SEEDS = PRIMARY_Q_SEEDS + EXPANSION_V2_SEEDS
PREVALENCE_GRID = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75)
FIXED_MIX_N = 16000


def resolve_default_paths(
    data_dir: Path | None, stage3_root: Path | None
) -> tuple[Path, Path]:
    if data_dir is None:
        cand = ROOT / "DATA/nfv2_processed"
        if not (cand / "unsw_X.npy").is_file():
            cand = ROOT.parents[1] / "DATA/nfv2_processed"
        data_dir = cand
    if stage3_root is None:
        cand = ROOT / "RESULTS/reruns/stage3"
        if not (cand / "erm_unsw/final/seed2026_artifacts/checkpoint.pt").is_file():
            cand = ROOT.parents[1] / "RESULTS/stage3_lodo/stage3"
        stage3_root = cand
    return data_dir, stage3_root


def derive_qtransport_12seed_and_prevalence(
    data_dir: Path, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    arr = {d: np.load(data_dir / f"{d}_X.npy", mmap_mode="r") for d in DOMAINS}
    ys = {d: np.load(data_dir / f"{d}_y.npy", mmap_mode="r") for d in DOMAINS}
    sp = {d: load_domain_split(data_dir, d) for d in DOMAINS}

    rows_12: list[dict] = []
    rows_prev: list[dict] = []

    with threadpool_limits(limits=1):
        for target in DOMAINS:
            te = sp[target]["test_idx"]
            tr_t = sp[target]["train_idx"]
            tx = np.asarray(arr[target][te], dtype=np.float32)
            ty = np.asarray(ys[target][te], dtype=np.int8)
            gid = np.asarray(sp[target]["row_group_id"][te])

            t_train_X = np.asarray(arr[target][tr_t], dtype=np.float32)
            t_train_y = np.asarray(ys[target][tr_t], dtype=np.int8)
            t_edges_full = fit_zi_edges(t_train_X)
            tx_q_full = transform_zi(tx, t_edges_full)

            # Precompute controlled target-train mixture quantile edges
            rng_mix = np.random.default_rng(202600 + DOMAINS.index(target))
            pos_pool = rng_mix.permutation(np.flatnonzero(t_train_y == 1))
            neg_pool = rng_mix.permutation(np.flatnonzero(t_train_y == 0))
            tx_q_by_pi: dict[float, np.ndarray] = {}
            for pi in PREVALENCE_GRID:
                n_pos = int(round(FIXED_MIX_N * pi))
                n_neg = FIXED_MIX_N - n_pos
                if n_pos > len(pos_pool) or n_neg > len(neg_pool):
                    raise ValueError(
                        f"{target} pi={pi}: insufficient pool pos={len(pos_pool)} neg={len(neg_pool)}"
                    )
                mix_idx = np.concatenate([pos_pool[:n_pos], neg_pool[:n_neg]])
                edges_pi = fit_zi_edges(t_train_X[mix_idx])
                tx_q_by_pi[pi] = transform_zi(tx, edges_pi)

            for seed in ALL_12_Q_SEEDS:
                seed_group = (
                    "primary_9" if seed in PRIMARY_Q_SEEDS else "expansion_v2_3"
                )
                rng = np.random.default_rng(seed + DOMAINS.index(target))
                parts = []
                for d in DOMAINS:
                    if d == target:
                        continue
                    tr = sp[d]["train_idx"]
                    ii = tr[rng.choice(len(tr), min(25000, len(tr)), replace=False)]
                    parts.append(
                        (
                            d,
                            np.asarray(arr[d][ii], dtype=np.float32),
                            np.asarray(ys[d][ii], dtype=np.int8),
                        )
                    )

                # Shared source scaler & pooled 78-D LR
                x_pool = np.concatenate([p[1] for p in parts], axis=0)
                y_pool = np.concatenate([p[2] for p in parts], axis=0)
                sh_prep, sh_scaler = fit_native(x_pool)
                tx_sh78 = native_views(tx, sh_prep, sh_scaler)["native78"]
                clf_pool78, _ = q_fit_lr(
                    native_views(x_pool, sh_prep, sh_scaler)["native78"], y_pool
                )
                sc_pool78 = clf_pool78.decision_function(tx_sh78)

                q_clfs = []
                q_tgt_scores, q_src_scores = [], []
                sh78_scores, ps78_scores, ps117_scores = [], [], []
                for _, xx, yy in parts:
                    s_edges = fit_zi_edges(xx)
                    clf_q, _ = q_fit_lr(transform_zi(xx, s_edges), yy)
                    q_clfs.append(clf_q)
                    q_tgt_scores.append(clf_q.decision_function(tx_q_full))
                    q_src_scores.append(
                        clf_q.decision_function(transform_zi(tx, s_edges))
                    )

                    clf_sh, _ = q_fit_lr(
                        native_views(xx, sh_prep, sh_scaler)["native78"], yy
                    )
                    sh78_scores.append(clf_sh.decision_function(tx_sh78))

                    s_prep, s_scaler = fit_native(xx)
                    v_src = native_views(xx, s_prep, s_scaler)
                    v_tx = native_views(tx, s_prep, s_scaler)
                    clf_78, _ = q_fit_lr(v_src["native78"], yy)
                    clf_117, _ = q_fit_lr(v_src["native117"], yy)
                    ps78_scores.append(clf_78.decision_function(v_tx["native78"]))
                    ps117_scores.append(
                        clf_117.decision_function(v_tx["native117"])
                    )

                arms_12 = {
                    "q_expert_median_inductive": np.median(
                        np.vstack(q_tgt_scores), axis=0
                    ),
                    "q_source_cdf_only": np.median(np.vstack(q_src_scores), axis=0),
                    "source_erm": sc_pool78,
                    "shared_native78": np.median(np.vstack(sh78_scores), axis=0),
                    "per_source_native78": np.median(
                        np.vstack(ps78_scores), axis=0
                    ),
                    "per_source_native117": np.median(
                        np.vstack(ps117_scores), axis=0
                    ),
                }
                for arm_name, sc in arms_12.items():
                    m = q_metrics(ty, sc, gid)
                    rows_12.append(
                        dict(
                            target=target,
                            seed=int(seed),
                            seed_group=seed_group,
                            method=arm_name,
                            row_auroc=m["row_auroc"],
                            group_auroc=m["group_auroc"],
                            row_auprc=m["row_auprc"],
                            group_auprc=m["group_auprc"],
                        )
                    )

                if seed in PRIMARY_Q_SEEDS:
                    # Controlled prevalence sweep for the 9 primary seeds
                    m_emp = q_metrics(
                        ty, arms_12["q_expert_median_inductive"], gid
                    )
                    rows_prev.append(
                        dict(
                            target=target,
                            seed=int(seed),
                            pi_train=float(t_train_y.mean()),
                            regime="empirical_full",
                            n_unlabeled=int(len(t_train_y)),
                            row_auroc=m_emp["row_auroc"],
                            group_auroc=m_emp["group_auroc"],
                            row_auprc=m_emp["row_auprc"],
                            group_auprc=m_emp["group_auprc"],
                        )
                    )
                    for pi in PREVALENCE_GRID:
                        sc_pi = np.median(
                            np.vstack(
                                [c.decision_function(tx_q_by_pi[pi]) for c in q_clfs]
                            ),
                            axis=0,
                        )
                        m_pi = q_metrics(ty, sc_pi, gid)
                        rows_prev.append(
                            dict(
                                target=target,
                                seed=int(seed),
                                pi_train=float(pi),
                                regime="controlled_16k",
                                n_unlabeled=FIXED_MIX_N,
                                row_auroc=m_pi["row_auroc"],
                                group_auroc=m_pi["group_auroc"],
                                row_auprc=m_pi["row_auprc"],
                                group_auprc=m_pi["group_auprc"],
                            )
                        )
            print(
                f"Q 12-seed + prevalence sweep completed for {target}",
                flush=True,
            )

    df_12 = pd.DataFrame(rows_12)
    df_prev = pd.DataFrame(rows_prev)
    df_12.to_csv(out / "qtransport_12seed_complete.csv", index=False)
    df_prev.to_csv(out / "qtransport_prevalence_sweep.csv", index=False)
    return df_12, df_prev


def derive_stage3_probes_and_audits(
    data_dir: Path, stage3_root: Path, out: Path, only_rq1: bool = False
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame]:
    head_hid_rows: list[dict] = []
    stair_25_rows: list[dict] = []
    rq1_audit_rows: list[dict] = []

    def cdf_tx(train_s, val_s):
        xs = np.sort(np.asarray(train_s, dtype=np.float64))
        return np.searchsorted(xs, np.asarray(val_s), side="right") / max(
            1, len(xs)
        )

    warmup_by_method = {
        "erm": 0,
        "dann": 0,
        "coral": 0,
        "groupdro": 0,
        "irm": 0,  # IRM warmup_weight is 1.0 == selected lambda 1.0
        "fishr": 1500,
        "boda": 500,
    }

    for target in DOMAINS:
        loader = LODODataLoader(
            data_dir=str(data_dir),
            target_domain=target,
            target_few_shot_n=0,
            target_few_shot_balanced=True,
            target_few_shot_policy=FEW_SHOT_POLICY_GROUP_NESTED,
        )
        loader.prepare()
        y = np.asarray(loader._target_y, dtype=np.int64)
        Xtarget = np.asarray(loader._target_X, dtype=np.float32)
        w_full = unique_row_weights(np.asarray(loader._target_X_unscaled))
        split = load_domain_split(data_dir, target)
        tr_idx = split["train_idx"]
        te_idx = np.sort(split["test_idx"])
        gids = split["row_group_id"]
        w_te = unique_row_weights(np.asarray(loader._target_X_unscaled)[te_idx])

        tr_ds = loader.get_train_datasets()
        steps_erm = len(
            build_train_loader(tr_ds, batch_size=4096, domain_balanced=False)
        )
        steps_bal = len(
            build_train_loader(tr_ds, batch_size=4095, domain_balanced=True)
        )

        # Load all 21 checkpoints (7 methods x 3 seeds) for this held-out target
        hid_map: dict[tuple[str, int], np.ndarray] = {}
        margin_map: dict[tuple[str, int], np.ndarray] = {}
        cdf_2026_cols = []

        for m in METHODS:
            for ms in MODEL_SEEDS:
                seed_json = json.loads(
                    (stage3_root / f"{m}_{target}/final/seed{ms}.json").read_text(
                        encoding="utf-8"
                    )
                )
                art = stage3_root / f"{m}_{target}/final/seed{ms}_artifacts"
                ts = np.load(art / "target_scores.npy")
                tl = np.load(art / "target_logits.npy")
                t_margin = (tl[:, 1] - tl[:, 0]).astype(np.float64)
                margin_map[(m, ms)] = t_margin

                best_epoch = int(seed_json.get("best_epoch", 1))
                steps_per_ep = steps_erm if m == "erm" else steps_bal
                best_step = best_epoch * steps_per_ep
                hp = seed_json.get("hparams", {})
                if m == "fishr":
                    w_iters = int(hp.get("fishr_anneal_iters", 1500))
                elif m == "boda":
                    w_iters = int(hp.get("boda_warmup_iters", 500))
                else:
                    w_iters = 0
                # Step index starts at 0, so penalty was active during epoch best_epoch iff best_step > w_iters
                active = bool(best_step > w_iters)
                rq1_audit_rows.append(
                    dict(
                        method=m,
                        target=target,
                        seed=ms,
                        best_epoch=best_epoch,
                        steps_per_epoch=steps_per_ep,
                        best_step=best_step,
                        warmup_iters=w_iters,
                        penalty_active=active,
                        source_row_auroc=float(seed_json["in_auroc"]),
                        target_row_auroc=float(roc_auc_score(y, ts)),
                        target_group_auroc=float(
                            roc_auc_score(y, ts, sample_weight=w_full)
                        ),
                        target_row_auprc=float(average_precision_score(y, ts)),
                        target_group_auprc=float(
                            average_precision_score(
                                y, ts, sample_weight=w_full
                            )
                        ),
                        target_row_prevalence=float(y.mean()),
                        target_group_prevalence=float(
                            np.average(y, weights=w_full)
                        ),
                    )
                )
                if only_rq1:
                    continue

                if ms == 2026:
                    sv = np.load(art / "source_val_scores.npy")
                    sv_y = np.load(art / "source_val_labels.npy")
                    orient = 1 if roc_auc_score(sv_y, sv) >= 0.5 else -1
                    cdf_2026_cols.append(orient * cdf_tx(sv, ts))

                ck = torch.load(
                    art / "checkpoint.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                bb = ERM(
                    in_dim=int(ck["in_dim"]),
                    n_classes=int(ck["n_classes"]),
                    hparams=ck["hparams"],
                    class_weights_per_domain={},
                    device="cpu",
                )
                bb_state = {
                    k: v
                    for k, v in ck["state_dict"].items()
                    if k.startswith("backbone.")
                }
                bb.load_state_dict(bb_state, strict=False)
                bb.eval()
                with torch.no_grad():
                    hid_map[(m, ms)] = (
                        bb.backbone(torch.from_numpy(Xtarget))
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

        if only_rq1:
            continue

        M_2026 = np.column_stack(cdf_2026_cols)

        # 1) Strict within-checkpoint 1-D head vs 64-D hidden across all 21 checkpoints x 15 support conditions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for s_seed in SUPPORT_SEEDS_5:
                for n in (20, 50, 100):
                    loader.configure_few_shot_split(
                        n=n,
                        seed=s_seed,
                        balanced=True,
                        policy=FEW_SHOT_POLICY_GROUP_NESTED,
                    )
                    fit = loader._few_shot_idx
                    ev = loader._cross_eval_mask
                    y_ev, w_ev, y_fit = y[ev], w_full[ev], y[fit]

                    for m in METHODS:
                        for ms in MODEL_SEEDS:
                            m1d = margin_map[(m, ms)]
                            h64 = hid_map[(m, ms)]

                            sgn = (
                                1.0
                                if roc_auc_score(y_fit, m1d[fit]) >= 0.5
                                else -1.0
                            )
                            sc_orient = sgn * m1d[ev]

                            clf_1d = LogisticRegression(
                                C=0.1, solver="lbfgs", max_iter=1000
                            ).fit(m1d[fit].reshape(-1, 1), y_fit)
                            sc_1d = clf_1d.predict_proba(
                                m1d[ev].reshape(-1, 1)
                            )[:, 1]

                            clf_64d = LogisticRegression(
                                C=0.1, solver="lbfgs", max_iter=1000
                            ).fit(h64[fit], y_fit)
                            sc_64d = clf_64d.predict_proba(h64[ev])[:, 1]

                            head_hid_rows.append(
                                dict(
                                    target=target,
                                    method=m,
                                    model_seed=ms,
                                    n_labeled=n,
                                    support_seed=s_seed,
                                    raw_head_group_auroc=float(
                                        roc_auc_score(
                                            y_ev, m1d[ev], sample_weight=w_ev
                                        )
                                    ),
                                    orient_head_group_auroc=float(
                                        roc_auc_score(
                                            y_ev, sc_orient, sample_weight=w_ev
                                        )
                                    ),
                                    orient_head_row_auroc=float(
                                        roc_auc_score(y_ev, sc_orient)
                                    ),
                                    lr_head_1d_group_auroc=float(
                                        roc_auc_score(
                                            y_ev, sc_1d, sample_weight=w_ev
                                        )
                                    ),
                                    lr_hidden_64d_group_auroc=float(
                                        roc_auc_score(
                                            y_ev, sc_64d, sample_weight=w_ev
                                        )
                                    ),
                                    lr_hidden_64d_row_auroc=float(
                                        roc_auc_score(y_ev, sc_64d)
                                    ),
                                )
                            )

        # 2) 25-support-seed expansion across balanced, uniform_group, and row_arrival
        cand_mask = np.zeros(len(y), dtype=bool)
        cand_mask[tr_idx] = True
        eval_mask = np.zeros(len(y), dtype=bool)
        eval_mask[te_idx] = True
        y_te = y[te_idx]
        s0_vec = M_2026[te_idx].mean(axis=1)
        s0_g_base = float(roc_auc_score(y_te, s0_vec, sample_weight=w_te))
        s0_r_base = float(roc_auc_score(y_te, s0_vec))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for s_seed in SUPPORT_SEEDS_25:
                # Precompute row-arrival stream on train_idx for this seed
                rng_arr = np.random.default_rng(s_seed + 10000 * DOMAINS.index(target))
                stream_idx = tr_idx[rng_arr.permutation(len(tr_idx))]
                stream_gids = gids[stream_idx]
                stream_y = y[stream_idx]
                _, first_pos = np.unique(stream_gids, return_index=True)
                ordered_pos = np.sort(first_pos)  # positions in stream_idx where each new EDG first appears
                ordered_rep_idx = stream_idx[ordered_pos]
                ordered_rep_y = stream_y[ordered_pos]

                pos_edg_positions = ordered_pos[ordered_rep_y == 1]
                neg_edg_positions = ordered_pos[ordered_rep_y == 0]

                for n in (20, 50, 100):
                    half = n // 2
                    flows_for_bal = int(
                        max(
                            pos_edg_positions[half - 1],
                            neg_edg_positions[half - 1],
                        )
                        + 1
                    )
                    flows_for_arr = int(ordered_pos[n - 1] + 1)

                    b_sp = build_group_nested_few_shot_split(
                        y,
                        gids,
                        n=n,
                        seed=s_seed,
                        balanced=True,
                        candidate_mask=cand_mask,
                        evaluation_mask=eval_mask,
                        policy=FEW_SHOT_POLICY_GROUP_NESTED,
                    )
                    u_sp = build_group_nested_few_shot_split(
                        y,
                        gids,
                        n=n,
                        seed=s_seed,
                        balanced=False,
                        candidate_mask=cand_mask,
                        evaluation_mask=eval_mask,
                        policy=FEW_SHOT_POLICY_GROUP_RANDOM_NESTED,
                    )
                    r_sup = ordered_rep_idx[:n]

                    regimes = [
                        ("balanced", b_sp["selected_indices"], flows_for_bal),
                        ("uniform_group", u_sp["selected_indices"], -1),
                        ("row_arrival", r_sup, flows_for_arr),
                    ]
                    for reg_name, sup_idx, raw_flows in regimes:
                        y_sup = y[sup_idx]
                        one_cls = bool(np.unique(y_sup).size < 2)
                        if one_cls:
                            s0f_g = s1_g = s2_g = s0_g_base
                            s3_g = h64_g = 0.5
                            s3_r = 0.5
                        else:
                            s0_sup = M_2026[sup_idx].mean(axis=1)
                            s0f_g = (
                                1.0 - s0_g_base
                                if roc_auc_score(y_sup, s0_sup) < 0.5
                                else s0_g_base
                            )
                            signs = np.array(
                                [
                                    1.0
                                    if roc_auc_score(y_sup, M_2026[sup_idx, j])
                                    >= 0.5
                                    else -1.0
                                    for j in range(M_2026.shape[1])
                                ]
                            )
                            M_or = M_2026 * signs
                            s1_g = float(
                                roc_auc_score(
                                    y_te,
                                    M_or[te_idx].mean(axis=1),
                                    sample_weight=w_te,
                                )
                            )
                            c_s2 = LogisticRegression(
                                C=0.1, solver="lbfgs", max_iter=1000
                            ).fit(M_or[sup_idx], y_sup)
                            s2_g = float(
                                roc_auc_score(
                                    y_te,
                                    c_s2.predict_proba(M_or[te_idx])[:, 1],
                                    sample_weight=w_te,
                                )
                            )
                            c_s3 = LogisticRegression(
                                C=0.1, solver="lbfgs", max_iter=1000
                            ).fit(Xtarget[sup_idx], y_sup)
                            p_s3 = c_s3.predict_proba(Xtarget[te_idx])[:, 1]
                            s3_g = float(
                                roc_auc_score(y_te, p_s3, sample_weight=w_te)
                            )
                            s3_r = float(roc_auc_score(y_te, p_s3))

                            # 3-seed ERM hidden-layer probe mean on same support
                            h_aucs = []
                            for ms in MODEL_SEEDS:
                                h_m = hid_map[("erm", ms)]
                                c_h = LogisticRegression(
                                    C=0.1, solver="lbfgs", max_iter=1000
                                ).fit(h_m[sup_idx], y_sup)
                                h_aucs.append(
                                    float(
                                        roc_auc_score(
                                            y_te,
                                            c_h.predict_proba(h_m[te_idx])[:, 1],
                                            sample_weight=w_te,
                                        )
                                    )
                                )
                            h64_g = float(np.mean(h_aucs))

                        stair_25_rows.append(
                            dict(
                                target=target,
                                sampling=reg_name,
                                n_labeled=n,
                                support_seed=s_seed,
                                n_attack_support=int(y_sup.sum()),
                                one_class_support=one_cls,
                                raw_flows_screened=raw_flows,
                                S0_group=s0_g_base,
                                S0_row=s0_r_base,
                                S0_flip_group=s0f_g,
                                S1_group=s1_g,
                                S2_group=s2_g,
                                ERM_hid64_3seed_group=h64_g,
                                S3_group=s3_g,
                                S3_row=s3_r,
                            )
                        )
        print(
            f"Stage-3 21-checkpoint probes & 25-seed staircase completed for {target}",
            flush=True,
        )

    df_rq1 = pd.DataFrame(rq1_audit_rows)
    df_rq1.to_csv(out / "rq1_fishr_and_auprc_audit.csv", index=False)
    if only_rq1:
        return None, None, df_rq1
    df_hh = pd.DataFrame(head_hid_rows)
    df_s25 = pd.DataFrame(stair_25_rows)
    df_hh.to_csv(out / "within_checkpoint_head_vs_hidden.csv", index=False)
    df_s25.to_csv(out / "staircase_25seed_and_passive.csv", index=False)
    return df_hh, df_s25, df_rq1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--stage3-root", type=Path, default=None)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "RESULTS/reruns/probe_controls",
    )
    p.add_argument(
        "--skip-q",
        action="store_true",
        help="Reuse existing qtransport_12seed_complete.csv and qtransport_prevalence_sweep.csv in output-dir.",
    )
    p.add_argument(
        "--only-rq1",
        action="store_true",
        help="Only regenerate rq1_fishr_and_auprc_audit.csv.",
    )
    p.add_argument(
        "--only-q",
        action="store_true",
        help="Only regenerate qtransport_12seed_complete.csv and qtransport_prevalence_sweep.csv.",
    )
    args = p.parse_args()
    data_dir, stage3_root = resolve_default_paths(
        args.data_dir, args.stage3_root
    )
    out = output_directory(args.output_dir)
    if not args.only_rq1 and not (
        args.skip_q
        and (out / "qtransport_12seed_complete.csv").is_file()
        and (out / "qtransport_prevalence_sweep.csv").is_file()
    ):
        derive_qtransport_12seed_and_prevalence(data_dir, out)
    if not args.only_q:
        derive_stage3_probes_and_audits(
            data_dir, stage3_root, out, only_rq1=args.only_rq1
        )
    print(f"All probe and prevalence control CSVs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
