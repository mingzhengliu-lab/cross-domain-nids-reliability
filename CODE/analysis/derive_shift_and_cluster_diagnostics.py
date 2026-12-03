"""Derive deterministic CPU conditional-shift, coarsened-clustering, and schedule-ablation tables.

Generates three read-only CSVs from archived splits, frozen Stage-3 checkpoints,
and processed NFv2 feature arrays without retraining any Stage-3 models:
  1. conditional_shift_and_q_features.csv (156 rows: 4 targets x 39 features,
     measuring benign/attack class-conditional Kolmogorov-Smirnov shift D_KS,
     standardized mean differences |SMD|, single-feature Q-TRANSPORT quantile
     substitution gains over Q-Source-CDF, and leave-one-feature-out reverts).
  2. coarsened_cluster_and_conflict_audit.csv (84 rows: all Stage-3 runs
     evaluated under coarsened log2-bucket and 0.5-SD near-duplicate behavioral
     clustering alongside exact 156-byte EDG and row weighting, plus exact
     cross-domain label-conflict pattern concentration statistics).
  3. rq4_consistent_schedule_ablation.csv (360 rows: Full-FT evaluated under a
     strictly uniform source-scheduled optimization protocol [zero target
     support-validation tuning] across all six budgets N in {10,20,50,100,500,1000},
     paired directly against the published N>=50 support-validated protocol).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "CODE/common")]

from nidsbed.calibration import scores_from_logits
from nidsbed.data_utils import (
    apply_source_train_preprocessor,
    exact_row_group_ids,
    fit_source_train_preprocessor,
    load_domain_split,
    unique_row_weights,
)
from nidsbed.datasets import FEW_SHOT_POLICY_GROUP_NESTED, LODODataLoader
from nidsbed.lib.misc import get_class_weights
from nidsbed.model_selection import (
    evaluate_score_arrays,
    metrics_at_fixed_threshold,
    predict_logits_batched,
    select_threshold_at_max_fpr,
)
from CODE.analysis.output_paths import output_directory
from CODE.analysis import rq4_inputs
from CODE.experiment_low_label.run_fixed_schedule_sensitivity import (
    build_algorithm,
    train_fixed_schedule,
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
SUPPORT_SEEDS = (11, 23, 37, 53, 71)
ALL_BUDGETS = (10, 20, 50, 100, 500, 1000)

DISCRETE_FEATURE_NAMES = {
    "PROTOCOL",
    "L7_PROTO",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_TYPE",
    "FTP_COMMAND_RET_CODE",
}


def resolve_default_paths(
    data_dir: Path | None, stage3_root: Path | None
) -> tuple[Path, Path]:
    data_dir = data_dir or ROOT / "DATA/nfv2_processed"
    stage3_root = stage3_root or rq4_inputs.RERUNS / "stage3"
    return data_dir, stage3_root


def row_keys(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x)
    return x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).reshape(-1)


def member(values: np.ndarray, sorted_reference: np.ndarray) -> np.ndarray:
    i = np.searchsorted(sorted_reference, values)
    valid = i < len(sorted_reference)
    result = np.zeros(len(values), dtype=bool)
    result[valid] = sorted_reference[i[valid]] == values[valid]
    return result


def derive_conditional_shift_and_q_features(
    data_dir: Path, out: Path
) -> pd.DataFrame:
    feat_names = (
        (ROOT / "DATA/nfv2_processed/feature_names.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(feat_names) == 39

    arr = {d: np.load(data_dir / f"{d}_X.npy", mmap_mode="r") for d in DOMAINS}
    ys = {d: np.load(data_dir / f"{d}_y.npy", mmap_mode="r") for d in DOMAINS}
    sp = {d: load_domain_split(data_dir, d) for d in DOMAINS}

    out_rows: list[dict] = []

    with threadpool_limits(limits=1):
        for target in DOMAINS:
            rng_ks = np.random.default_rng(202688 + DOMAINS.index(target))
            tr_t = sp[target]["train_idx"]
            te_t = sp[target]["test_idx"]
            xt_tr = np.asarray(arr[target][tr_t], dtype=np.float32)
            yt_tr = np.asarray(ys[target][tr_t], dtype=np.int8)
            tx = np.asarray(arr[target][te_t], dtype=np.float32)
            ty = np.asarray(ys[target][te_t], dtype=np.int8)
            gid = np.asarray(sp[target]["row_group_id"][te_t])

            # Subsample up to 40,000 benign and 40,000 attack rows per side for exact KS & SMD
            src_x_list, src_y_list = [], []
            for d in DOMAINS:
                if d == target:
                    continue
                tr_d = sp[d]["train_idx"]
                sub_i = tr_d[rng_ks.choice(len(tr_d), min(50000, len(tr_d)), replace=False)]
                src_x_list.append(np.asarray(arr[d][sub_i], dtype=np.float32))
                src_y_list.append(np.asarray(ys[d][sub_i], dtype=np.int8))
            xs_pool = np.concatenate(src_x_list, axis=0)
            ys_pool = np.concatenate(src_y_list, axis=0)

            prep = fit_source_train_preprocessor(xs_pool)
            xs_39, _ = apply_source_train_preprocessor(xs_pool, prep)
            xt_39, _ = apply_source_train_preprocessor(xt_tr, prep)
            s_mean = xs_39.mean(axis=0, keepdims=True)
            s_std = np.where(xs_39.std(axis=0, keepdims=True) < 1e-6, 1.0, xs_39.std(axis=0, keepdims=True))
            xs_78 = np.clip((xs_39 - s_mean) / s_std, -10.0, 10.0)
            xt_78 = np.clip((xt_39 - s_mean) / s_std, -10.0, 10.0)

            ks_b, ks_a, smd_b, smd_a = [], [], [], []
            for j in range(39):
                for cls, ks_acc, smd_acc in ((0, ks_b, smd_b), (1, ks_a, smd_a)):
                    sv = xs_78[ys_pool == cls, j]
                    tv = xt_78[yt_tr == cls, j]
                    ks_stat = float(ks_2samp(sv, tv).statistic)
                    denom = float(np.sqrt(0.5 * (np.var(sv) + np.var(tv))) + 1e-8)
                    smd_val = float(abs(np.mean(tv) - np.mean(sv)) / denom)
                    ks_acc.append(ks_stat)
                    smd_acc.append(smd_val)

            # Single-feature Q-TRANSPORT substitution & revert across the 9 primary seeds
            t_edges = fit_zi_edges(xt_tr)
            tx_qt = transform_zi(tx, t_edges)

            base_src_aucs, base_tgt_aucs = [], []
            single_add_aucs = np.zeros((len(PRIMARY_Q_SEEDS), 39), dtype=np.float64)
            single_rev_aucs = np.zeros((len(PRIMARY_Q_SEEDS), 39), dtype=np.float64)

            for s_idx, seed in enumerate(PRIMARY_Q_SEEDS):
                rng = np.random.default_rng(seed + DOMAINS.index(target))
                experts = []
                tx_qd_per_exp = []
                for d in DOMAINS:
                    if d == target:
                        continue
                    tr = sp[d]["train_idx"]
                    ii = tr[rng.choice(len(tr), min(25000, len(tr)), replace=False)]
                    xx = np.asarray(arr[d][ii], dtype=np.float32)
                    yy = np.asarray(ys[d][ii], dtype=np.int8)
                    ed_d = fit_zi_edges(xx)
                    clf_d, _ = q_fit_lr(transform_zi(xx, ed_d), yy)
                    experts.append(clf_d)
                    tx_qd_per_exp.append(transform_zi(tx, ed_d))

                # Precompute base expert decision scores: shape (3, N_test)
                sc_src_3 = np.vstack(
                    [clf.decision_function(qd) for clf, qd in zip(experts, tx_qd_per_exp)]
                )
                sc_tgt_3 = np.vstack(
                    [clf.decision_function(tx_qt) for clf in experts]
                )
                base_src_aucs.append(q_metrics(ty, np.median(sc_src_3, axis=0), gid)["group_auroc"])
                base_tgt_aucs.append(q_metrics(ty, np.median(sc_tgt_3, axis=0), gid)["group_auroc"])

                for j in range(39):
                    cols = [j, j + 39, j + 78]
                    # Delta contribution of feature j for each of the 3 experts
                    delta_j = np.vstack(
                        [
                            (tx_qt[:, cols] - qd[:, cols]) @ clf.coef_[0, cols]
                            for clf, qd in zip(experts, tx_qd_per_exp)
                        ]
                    )
                    sc_add = np.median(sc_src_3 + delta_j, axis=0)
                    sc_rev = np.median(sc_tgt_3 - delta_j, axis=0)
                    single_add_aucs[s_idx, j] = q_metrics(ty, sc_add, gid)["group_auroc"]
                    single_rev_aucs[s_idx, j] = q_metrics(ty, sc_rev, gid)["group_auroc"]

            mean_src_auc = float(np.mean(base_src_aucs))
            mean_tgt_auc = float(np.mean(base_tgt_aucs))
            for j, fname in enumerate(feat_names):
                out_rows.append(
                    dict(
                        target=target,
                        feature_idx=j,
                        feature_name=fname,
                        benign_ks=ks_b[j],
                        attack_ks=ks_a[j],
                        benign_abs_smd=smd_b[j],
                        attack_abs_smd=smd_a[j],
                        q_source_cdf_group_auroc=mean_src_auc,
                        q_transport_group_auroc=mean_tgt_auc,
                        single_feature_q_gain=float(single_add_aucs[:, j].mean() - mean_src_auc),
                        leave_one_out_q_revert_gain=float(single_rev_aucs[:, j].mean() - mean_tgt_auc),
                    )
                )
            print(
                f"Conditional shift & Q-feature attribution {target}: "
                f"mean KS benign={np.mean(ks_b):.3f}, attack={np.mean(ks_a):.3f}",
                flush=True,
            )

    df = pd.DataFrame(out_rows)
    df.to_csv(out / "conditional_shift_and_q_features.csv", index=False)
    return df


def make_coarse_keys(
    x_raw: np.ndarray, prep: dict, s_mean: np.ndarray, s_std: np.ndarray, feat_names: list[str], mode: str
) -> np.ndarray:
    """Build coarsened behavioral-template integer arrays per flow."""
    n = len(x_raw)
    codes = np.empty((n, 39), dtype=np.int32)
    xf, inv_f = apply_source_train_preprocessor(x_raw, prep)
    z_std = np.clip((xf - s_mean) / s_std, -10.0, 10.0)
    inv = inv_f > 0.5

    for j, name in enumerate(feat_names):
        col = np.asarray(x_raw[:, j], dtype=np.float64)
        bad = inv[:, j] | ~np.isfinite(col) | (np.abs(col) >= 1e9)
        if name in DISCRETE_FEATURE_NAMES:
            v = np.where(bad, -999999, np.rint(np.clip(col, -1e6, 1e6)).astype(np.int32))
        elif mode == "log2":
            pos = np.where(bad | (col <= 0), 0.0, col)
            neg = np.where(bad | (col >= 0), 0.0, -col)
            b = np.where(
                bad,
                -999,
                np.where(
                    col == 0,
                    0,
                    np.where(
                        col > 0,
                        1 + np.floor(np.log2(1.0 + pos)).astype(np.int32),
                        -(1 + np.floor(np.log2(1.0 + neg)).astype(np.int32)),
                    ),
                ),
            )
            v = b
        elif mode == "sd05":
            v = np.where(bad, -999, np.rint(np.clip(z_std[:, j], -5.0, 5.0) * 2.0).astype(np.int32))
        else:
            raise ValueError(mode)
        codes[:, j] = v
    return row_keys(codes)


def class_cluster_weights(cluster_keys: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """Assign each row weight 1 / count(cluster, y) so each (template, class) has unit weight."""
    _, inv_all = np.unique(cluster_keys, return_inverse=True)
    n_clusters = int(inv_all.max() + 1)
    pair_id = inv_all * 2 + np.asarray(y, dtype=np.int64)
    counts = np.bincount(pair_id)
    weights = 1.0 / counts[pair_id]
    return weights, n_clusters


def derive_coarsened_clusters_and_conflicts(
    data_dir: Path, stage3_root: Path, out: Path
) -> pd.DataFrame:
    feat_names = (
        (ROOT / "DATA/nfv2_processed/feature_names.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    name_to_idx = {n: i for i, n in enumerate(feat_names)}

    xs = {d: np.load(data_dir / f"{d}_X.npy", mmap_mode="r") for d in DOMAINS}
    ys = {d: np.load(data_dir / f"{d}_y.npy") for d in DOMAINS}
    splits = {d: load_domain_split(data_dir, d) for d in DOMAINS}

    train_keys = {}
    for d in DOMAINS:
        keys = row_keys(xs[d])
        tr = splits[d]["train_idx"]
        train_keys[d] = {
            label: np.unique(keys[tr[ys[d][tr] == label]]) for label in (0, 1)
        }

    rows: list[dict] = []
    for target in DOMAINS:
        x_t = np.asarray(xs[target], dtype=np.float32)
        y_t = np.asarray(ys[target], dtype=np.int8)
        sp = splits[target]
        gid = sp["row_group_id"]
        te = sp["test_idx"]

        # Conflict concentration audit on test set
        keys = row_keys(x_t)
        src_keys = {
            label: np.unique(
                np.concatenate([train_keys[d][label] for d in DOMAINS if d != target])
            )
            for label in (0, 1)
        }
        m0, m1 = member(keys, src_keys[0]), member(keys, src_keys[1])
        opp_te = np.where(y_t[te] == 1, m0[te], m1[te])
        n_conf_rows = int(opp_te.sum())
        te_gids = gid[te]
        conf_gids, conf_counts = np.unique(te_gids[opp_te], return_counts=True)
        n_conf_edgs = int(len(conf_gids))
        if n_conf_edgs > 0:
            order = np.argsort(-conf_counts)
            top1_gid = int(conf_gids[order[0]])
            top1_rows = int(conf_counts[order[0]])
            top3_rows = int(conf_counts[order[:3]].sum())
            top1_share = float(top1_rows / n_conf_rows)
            top3_share = float(top3_rows / n_conf_rows)
            rep_row = x_t[te[np.flatnonzero(te_gids == top1_gid)[0]]]
            top1_proto = int(round(float(rep_row[name_to_idx["PROTOCOL"]])))
            top1_pkts = float(rep_row[name_to_idx["IN_PKTS"]])
            top1_bytes = float(rep_row[name_to_idx["IN_BYTES"]])
            top1_dur = float(rep_row[name_to_idx["FLOW_DURATION_MILLISECONDS"]])
        else:
            top1_rows = top3_rows = 0
            top1_share = top3_share = 0.0
            top1_proto = -1
            top1_pkts = top1_bytes = top1_dur = 0.0

        # Source preprocessor for coarse binning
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

        edg_counts = np.bincount(gid)
        w_edg = 1.0 / edg_counts[gid]
        n_edgs = int(len(edg_counts))

        k_log2 = make_coarse_keys(x_t, prep, s_mean, s_std, feat_names, "log2")
        w_log2, n_log2 = class_cluster_weights(k_log2, y_t)

        k_sd05 = make_coarse_keys(x_t, prep, s_mean, s_std, feat_names, "sd05")
        w_sd05, n_sd05 = class_cluster_weights(k_sd05, y_t)

        print(
            f"Coarse & conflict {target}: EDGs={n_edgs}, log2={n_log2}, sd05={n_sd05}; "
            f"test conflict rows={n_conf_rows} in {n_conf_edgs} EDGs (top1={top1_rows})",
            flush=True,
        )

        for method in METHODS:
            for seed in MODEL_SEEDS:
                art = stage3_root / f"{method}_{target}" / "final" / f"seed{seed}_artifacts"
                sc = np.load(art / "target_scores.npy")
                yl = np.load(art / "target_labels.npy")
                if not np.array_equal(yl, y_t):
                    raise ValueError(f"{method}/{target}/{seed}: target_labels order mismatch")
                rows.append(
                    dict(
                        method=method,
                        target=target,
                        seed=seed,
                        n_retained_rows=int(len(y_t)),
                        n_retained_edgs=n_edgs,
                        n_coarse_log2_clusters=n_log2,
                        n_coarse_sd05_clusters=n_sd05,
                        n_test_conflict_rows=n_conf_rows,
                        n_test_conflict_edgs=n_conf_edgs,
                        top1_conflict_edg_rows=top1_rows,
                        top1_conflict_share=top1_share,
                        top3_conflict_share=top3_share,
                        top1_protocol=top1_proto,
                        top1_in_pkts=top1_pkts,
                        top1_in_bytes=top1_bytes,
                        top1_duration_ms=top1_dur,
                        row_auroc=float(roc_auc_score(y_t, sc)),
                        edg_group_auroc=float(roc_auc_score(y_t, sc, sample_weight=w_edg)),
                        coarse_log2_auroc=float(roc_auc_score(y_t, sc, sample_weight=w_log2)),
                        coarse_sd05_auroc=float(roc_auc_score(y_t, sc, sample_weight=w_sd05)),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(out / "coarsened_cluster_and_conflict_audit.csv", index=False)
    return df


def derive_consistent_schedule_ablation(
    data_dir: Path, stage3_root: Path, out: Path,
    threshold_policies: Path = rq4_inputs.POLICIES,
) -> pd.DataFrame:
    pub_ft = rq4_inputs.read_grid(threshold_policies, DOMAINS, ALL_BUDGETS, ("full_ft",),
                                  MODEL_SEEDS, SUPPORT_SEEDS).droplevel("mode")

    rows: list[dict] = []
    device = "cpu"

    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for target in DOMAINS:
            loader = LODODataLoader(
                data_dir=str(data_dir), target_domain=target, target_few_shot_n=0
            )
            loader.prepare()
            source_val = loader.get_source_val_per_domain()
            src_x_all = np.concatenate([source_val[d][0] for d in loader.source_domains], axis=0)
            src_y_all = np.concatenate(
                [np.asarray(source_val[d][1], dtype=np.int64) for d in loader.source_domains],
                axis=0,
            )

            ckpts = {}
            for ms in MODEL_SEEDS:
                cpath = (
                    stage3_root
                    / f"erm_{target}"
                    / "final"
                    / f"seed{ms}_artifacts"
                    / "checkpoint.pt"
                )
                if "source_checkpoint_sha256" in pub_ft:
                    hashes = pub_ft.xs((target, ms), level=("target", "checkpoint_seed"))["source_checkpoint_sha256"]
                    if not hashes.eq(rq4_inputs.sha256(cpath)).all():
                        raise ValueError(f"Source checkpoint differs from primary policy for {target}, seed {ms}")
                ckpts[ms] = torch.load(cpath, map_location="cpu")

            for n in ALL_BUDGETS:
                for ss in SUPPORT_SEEDS:
                    loader.configure_few_shot_split(
                        n=n,
                        seed=ss,
                        balanced=True,
                        policy=FEW_SHOT_POLICY_GROUP_NESTED,
                    )
                    support = loader.get_few_shot_dataset(domain_label=0, subset="train")
                    eval_X, eval_y = loader.get_cross_domain_eval_excluding_few_shot()
                    eval_X_raw, _ = loader.get_cross_domain_eval_unscaled_excluding_few_shot()
                    eval_weights = unique_row_weights(eval_X_raw)
                    cw = {0: get_class_weights(support.y.cpu().numpy(), device=device)}

                    for ms in MODEL_SEEDS:
                        ckpt = ckpts[ms]
                        lr = float(ckpt["hparams"]["lr"])
                        epochs = int(ckpt["best_epoch"])
                        alg = build_algorithm(ckpt, "full_ft", cw, device, ms)
                        train_fixed_schedule(
                            alg,
                            mode="full_ft",
                            train_dataset=support,
                            device=device,
                            optimization_seed=ms,
                            lr=lr,
                            fixed_epochs=epochs,
                        )
                        eval_logits = predict_logits_batched(
                            alg, eval_X, batch_size=16384, device=device
                        )
                        eval_prob = scores_from_logits(eval_logits, temperature=1.0)
                        eval_margin = (
                            eval_logits[:, 1].astype(np.float64)
                            - eval_logits[:, 0].astype(np.float64)
                        )
                        t_metrics = evaluate_score_arrays(
                            eval_y,
                            eval_prob,
                            preds=np.argmax(eval_logits, axis=1),
                            unique_weights=eval_weights,
                        )

                        src_logits = predict_logits_batched(
                            alg, src_x_all, batch_size=16384, device=device
                        )
                        src_prob = scores_from_logits(src_logits, temperature=1.0)
                        src_margin = (
                            src_logits[:, 1].astype(np.float64)
                            - src_logits[:, 0].astype(np.float64)
                        )

                        sel_p = select_threshold_at_max_fpr(src_y_all, src_prob, 0.01)
                        ev_p = metrics_at_fixed_threshold(eval_y, eval_prob, sel_p["threshold"])

                        sel_m = select_threshold_at_max_fpr(src_y_all, src_margin, 0.01)
                        ev_m = metrics_at_fixed_threshold(eval_y, eval_margin, sel_m["threshold"])

                        prow = pub_ft.loc[(target, n, ms, ss)]
                        rows.append(
                            dict(
                                target=target,
                                n_labeled=int(n),
                                checkpoint_seed=int(ms),
                                support_seed=int(ss),
                                fixed_lr=lr,
                                fixed_epochs=epochs,
                                fixed_row_auroc=float(t_metrics["auroc"]),
                                fixed_group_auroc=float(t_metrics["unique_auroc"]),
                                fixed_softmax_cutoff=float(sel_p["threshold"]),
                                fixed_softmax_fpr=float(ev_p["fpr"]),
                                fixed_softmax_tpr=float(ev_p["tpr"]),
                                fixed_logit_cutoff=float(sel_m["threshold"]),
                                fixed_logit_fpr=float(ev_m["fpr"]),
                                fixed_logit_tpr=float(ev_m["tpr"]),
                                published_protocol=(
                                    "source_scheduled" if n <= 20 else "support_val_selected"
                                ),
                                published_row_auroc=float(prow["published_row_auc"]),
                                published_group_auroc=float(prow["published_group_auc"]),
                                published_softmax_fpr=float(prow["source_fpr"]),
                                published_softmax_tpr=float(prow["source_tpr"]),
                            )
                        )
            print(f"Consistent-schedule Full-FT {target}: 90 runs completed", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "rq4_consistent_schedule_ablation.csv", index=False)
    return df


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--stage3-root", type=Path, default=None)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "RESULTS/reruns/shift_diagnostics",
    )
    p.add_argument("--threshold-policies", type=Path, default=rq4_inputs.POLICIES,
                   help="Primary-schedule threshold policies to pair with the fixed-schedule control.")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    data_dir, stage3_root = resolve_default_paths(args.data_dir, args.stage3_root)
    out = output_directory(args.output_dir)

    if not (args.skip_existing and (out / "conditional_shift_and_q_features.csv").is_file()):
        derive_conditional_shift_and_q_features(data_dir, out)
    if not (args.skip_existing and (out / "coarsened_cluster_and_conflict_audit.csv").is_file()):
        derive_coarsened_clusters_and_conflicts(data_dir, stage3_root, out)
    rq4_inputs.run_with_policy(
        out / "rq4_consistent_schedule_ablation.csv", args.threshold_policies,
        [(data_dir, "*.npy"), (data_dir / "splits", "*_split.npz"),
         (stage3_root, "erm_*/final/seed*_artifacts/checkpoint.pt")],
        args.skip_existing, lambda: derive_consistent_schedule_ablation(
            data_dir, stage3_root, out, threshold_policies=args.threshold_policies))
    print(f"All shift and clustering diagnostic CSVs written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
