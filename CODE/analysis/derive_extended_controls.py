"""Derive P0 and P1 extended diagnostic controls without neural retraining.

Generates four deterministic, read-only companion CSVs from archived splits,
frozen Stage-3 / RQ4 checkpoints, and processed NFv2 feature arrays:
  1. qtransport_cdf_controls.csv (144 rows: 4 targets x 9 seeds x 4 arms,
     isolating Source-CDF-only and Target-Std78 against Q-TRANSPORT and
     Per-source Native78 on identical source subsamples).
  2. staircase_hidden_probes.csv (300 rows: 4 targets x 3 budgets x 5 support
     seeds x 5 probes, adding the frozen 64-D ERM hidden-layer probe S2-hid64
     and the 85-D feature+score probe S3+scores alongside S2 and S3).
  3. rq4_oracle_and_source_policies.csv (480 rows: N>=50 adapted checkpoints
     with non-operational target-test low-FPR oracle capacity and five
     source-only 1% FPR threshold aggregation rules).
  4. rq4_calibration_logit.csv (960 rows: paired +100/+500 target threshold
     calibration using raw logit differences z1 - z0 to eliminate softmax
     saturation) and rq1_fixed_test_split.csv (84 rows: RQ1 evaluated on the
     fixed 10% target test partitions used in RQ3/RQ4).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "CODE/common")]

# Torch-dependent modules (ERM, LODODataLoader, model_selection) are imported lazily
# inside the staircase and RQ4 derivations so that `--only qtransport-controls` and
# `--help` run in the CPU requirements-qtransport.txt environment without PyTorch.
from nidsbed.data_utils import (
    apply_source_train_preprocessor,
    exact_row_group_ids,
    fit_source_train_preprocessor,
    load_domain_split,
    unique_row_weights,
)
from CODE.analysis.output_paths import output_directory
from CODE.analysis.roc_oracle import oracle_test_tpr_at_fpr, select_weighted_fpr_cutoff
from CODE.experiment_low_label.run_qtransport_fair_cpu_v2 import (
    DEFAULT_SEEDS as Q_SEEDS,
    fit_lr as q_fit_lr,
    fit_zi_edges,
    metrics as q_metrics,
    transform_zi,
)
from CODE.experiment_low_label.run_matched_expert_control import (
    fit_native,
    native_views,
)
from CODE.experiment_sensitivity.common import check_groups, load_indices

DOMAINS = ("unsw", "cic", "bot", "ton")
METHODS = ("erm", "dann", "coral", "groupdro", "irm", "fishr", "boda")
SUPPORT_SEEDS = (11, 23, 37, 53, 71)
MODEL_SEEDS = (2026, 2027, 2028)
HIGH_BUDGETS = (50, 100, 500, 1000)
MODES = ("full_ft", "target_only")


def derive_qtransport_controls(data_dir: Path, out: Path) -> pd.DataFrame:
    arr = {d: np.load(data_dir / f"{d}_X.npy", mmap_mode="r") for d in DOMAINS}
    ys = {d: np.load(data_dir / f"{d}_y.npy", mmap_mode="r") for d in DOMAINS}
    sp = {d: load_domain_split(data_dir, d) for d in DOMAINS}

    rows: list[dict] = []
    with threadpool_limits(limits=1):
        for target in DOMAINS:
            te = sp[target]["test_idx"]
            tr_t = sp[target]["train_idx"]
            tx = np.asarray(arr[target][te], dtype=np.float32)
            ty = np.asarray(ys[target][te], dtype=np.int8)
            gid = np.asarray(sp[target]["row_group_id"][te])
            t_edges = fit_zi_edges(np.asarray(arr[target][tr_t], dtype=np.float32))
            tx_q_tgt = transform_zi(tx, t_edges)
            t_prep, t_scaler = fit_native(
                np.asarray(arr[target][tr_t], dtype=np.float32)
            )
            tx_nat78_tgt = native_views(tx, t_prep, t_scaler)["native78"]

            for seed in Q_SEEDS:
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
                q_tgt_scores, q_src_scores = [], []
                nat_src_scores, nat_tgt_scores = [], []
                for _, xx, yy in parts:
                    s_edges = fit_zi_edges(xx)
                    clf_q, _ = q_fit_lr(transform_zi(xx, s_edges), yy)
                    q_tgt_scores.append(clf_q.decision_function(tx_q_tgt))
                    q_src_scores.append(
                        clf_q.decision_function(transform_zi(tx, s_edges))
                    )

                    s_prep, s_scaler = fit_native(xx)
                    xx_nat78 = native_views(xx, s_prep, s_scaler)["native78"]
                    tx_nat78_src = native_views(tx, s_prep, s_scaler)["native78"]
                    clf_n, _ = q_fit_lr(xx_nat78, yy)
                    nat_src_scores.append(clf_n.decision_function(tx_nat78_src))
                    nat_tgt_scores.append(clf_n.decision_function(tx_nat78_tgt))

                arms = {
                    "q_expert_median_inductive": np.median(
                        np.vstack(q_tgt_scores), axis=0
                    ),
                    "q_source_cdf_only": np.median(np.vstack(q_src_scores), axis=0),
                    "per_source_native78": np.median(
                        np.vstack(nat_src_scores), axis=0
                    ),
                    "target_std_native78": np.median(
                        np.vstack(nat_tgt_scores), axis=0
                    ),
                }
                for arm_name, sc in arms.items():
                    m = q_metrics(ty, sc, gid)
                    rows.append(
                        dict(
                            target=target,
                            seed=int(seed),
                            method=arm_name,
                            row_auroc=m["row_auroc"],
                            group_auroc=m["group_auroc"],
                            row_auprc=m["row_auprc"],
                            group_auprc=m["group_auprc"],
                            row_tpr_at_fpr1=m["row_tpr_at_fpr1"],
                            group_tpr_at_fpr1=m["group_tpr_at_fpr1"],
                        )
                    )
            print(f"Q-controls {target}: completed 9 seeds x 4 arms", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "qtransport_cdf_controls.csv", index=False)
    return df


def derive_staircase_and_rq1_test(
    data_dir: Path, stage3_root: Path, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch
    from nidsbed.algorithms.erm import ERM
    from nidsbed.datasets import FEW_SHOT_POLICY_GROUP_NESTED, LODODataLoader

    stair_rows: list[dict] = []
    rq1_test_rows: list[dict] = []

    def cdf_tx(train_s, val_s):
        xs = np.sort(np.asarray(train_s, dtype=np.float64))
        return np.searchsorted(xs, np.asarray(val_s), side="right") / max(1, len(xs))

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
        te_idx = split["test_idx"]
        w_te = unique_row_weights(np.asarray(loader._target_X_unscaled)[te_idx])

        # RQ1 fixed-test-split evaluation across all 7 methods x 3 seeds
        for m in METHODS:
            for s_seed in MODEL_SEEDS:
                art = (
                    stage3_root
                    / f"{m}_{target}/final/seed{s_seed}_artifacts"
                )
                ts = np.load(art / "target_scores.npy")
                ty_c = np.load(art / "target_labels.npy")
                if not np.array_equal(ty_c, y):
                    raise ValueError(f"RQ1 label mismatch: {art}")
                rq1_test_rows.append(
                    dict(
                        method=m,
                        target=target,
                        seed=s_seed,
                        retained_row_auroc=float(roc_auc_score(y, ts)),
                        retained_group_auroc=float(
                            roc_auc_score(y, ts, sample_weight=w_full)
                        ),
                        test_row_auroc=float(roc_auc_score(y[te_idx], ts[te_idx])),
                        test_group_auroc=float(
                            roc_auc_score(
                                y[te_idx], ts[te_idx], sample_weight=w_te
                            )
                        ),
                    )
                )

        # Extract frozen 64-D penultimate features from seed2026 ERM-cw checkpoint
        erm_ckpt_path = (
            stage3_root / f"erm_{target}/final/seed2026_artifacts/checkpoint.pt"
        )
        ck = torch.load(erm_ckpt_path, map_location="cpu", weights_only=False)
        erm_model = ERM(
            in_dim=int(ck["in_dim"]),
            n_classes=int(ck["n_classes"]),
            hparams=ck["hparams"],
            class_weights_per_domain={},
            device="cpu",
        )
        erm_model.load_state_dict(ck["state_dict"], strict=True)
        erm_model.eval()
        with torch.no_grad():
            hid64_erm = (
                erm_model.backbone(torch.from_numpy(Xtarget))
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        # Also extract frozen 64-D features from all 7 seed2026 models to get mean 7-model hidden probe
        hid_all = []
        tgt_cdf = {}
        for m in METHODS:
            art = stage3_root / f"{m}_{target}/final/seed2026_artifacts"
            sv = np.load(art / "source_val_scores.npy")
            sv_y = np.load(art / "source_val_labels.npy")
            tv = np.load(art / "target_scores.npy")
            orient = 1 if roc_auc_score(sv_y, sv) >= 0.5 else -1
            tgt_cdf[m] = orient * cdf_tx(sv, tv)

            m_ck = torch.load(
                art / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            bb_model = ERM(
                in_dim=int(m_ck["in_dim"]),
                n_classes=int(m_ck["n_classes"]),
                hparams=m_ck["hparams"],
                class_weights_per_domain={},
                device="cpu",
            )
            bb_State = {
                k: v
                for k, v in m_ck["state_dict"].items()
                if k.startswith("backbone.")
            }
            bb_model.load_state_dict(bb_State, strict=False)
            bb_model.eval()
            with torch.no_grad():
                hid_all.append(
                    bb_model.backbone(torch.from_numpy(Xtarget))
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

        M = np.column_stack([tgt_cdf[m] for m in METHODS])
        H7_concat = np.hstack(hid_all)  # 448-D frozen 7-backbone concat

        for s_seed in SUPPORT_SEEDS:
            for n in (20, 50, 100):
                loader.configure_few_shot_split(
                    n=n,
                    seed=s_seed,
                    balanced=True,
                    policy=FEW_SHOT_POLICY_GROUP_NESTED,
                )
                fit = loader._few_shot_idx
                ev = loader._cross_eval_mask
                signs = np.array(
                    [
                        1 if roc_auc_score(y[fit], M[fit, j]) >= 0.5 else -1
                        for j in range(M.shape[1])
                    ],
                    dtype=np.float64,
                )
                M1 = M * signs
                X_plus_M1 = np.hstack([Xtarget, M1.astype(np.float32)])

                probes = {
                    "S2_scores7": M1,
                    "S2_hid64_erm": hid64_erm,
                    "S2_hid448_all7": H7_concat,
                    "S3_features78": Xtarget,
                    "S3_features78_plus_scores7": X_plus_M1,
                }
                for p_name, feat_mat in probes.items():
                    clf = LogisticRegression(
                        C=0.1, max_iter=1000, solver="lbfgs"
                    ).fit(feat_mat[fit], y[fit])
                    sc = clf.predict_proba(feat_mat)[:, 1]
                    stair_rows.append(
                        dict(
                            target=target,
                            n_labeled=n,
                            support_seed=s_seed,
                            probe=p_name,
                            auroc_eval_row=float(roc_auc_score(y[ev], sc[ev])),
                            auroc_eval_group=float(
                                roc_auc_score(
                                    y[ev], sc[ev], sample_weight=w_full[ev]
                                )
                            ),
                            support_auroc=float(roc_auc_score(y[fit], sc[fit])),
                        )
                    )
        print(f"Staircase & RQ1-test {target}: completed", flush=True)

    df_stair = pd.DataFrame(stair_rows)
    df_rq1 = pd.DataFrame(rq1_test_rows)
    df_stair.to_csv(out / "staircase_hidden_probes.csv", index=False)
    df_rq1.to_csv(out / "rq1_fixed_test_split.csv", index=False)
    return df_stair, df_rq1


def derive_rq4_extended(
    data_dir: Path, adaptation_root: Path, out: Path, device: str = "cpu"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch
    from nidsbed.algorithms.erm import ERM
    from nidsbed.datasets import LODODataLoader
    from nidsbed.model_selection import (
        metrics_at_fixed_threshold,
        predict_logits_batched,
        select_threshold_at_max_fpr,
    )

    cal_indices = load_indices(data_dir)
    pol_rows: list[dict] = []
    cal_logit_rows: list[dict] = []

    # Precompute within-domain validation benign EDG weights
    val_neg_group_w = {}
    for d in DOMAINS:
        sp = load_domain_split(data_dir, d)
        y_d = np.load(data_dir / f"{d}_y.npy", mmap_mode="r")
        v_idx = sp["val_idx"]
        v_neg = v_idx[y_d[v_idx] == 0]
        g_neg = sp["row_group_id"][v_neg]
        _, inv, cnt = np.unique(g_neg, return_inverse=True, return_counts=True)
        val_neg_group_w[d] = 1.0 / cnt[inv]

    for target in DOMAINS:
        loader = LODODataLoader(
            data_dir=str(data_dir), target_domain=target, target_few_shot_n=0
        )
        loader.prepare()
        features = np.asarray(loader._target_X)
        labels = np.asarray(loader._target_y, dtype=np.int64)
        split = load_domain_split(data_dir, target)
        test_idx = np.sort(split["test_idx"])
        train_idx = split["train_idx"]
        gids = split["row_group_id"]

        src_doms = list(loader.source_domains)
        src_blocks = [
            loader._val[d][0][loader._val[d][1] == 0] for d in src_doms
        ]
        src_X_cat = np.concatenate(src_blocks, axis=0)
        w_equal_dom = np.concatenate(
            [np.full(len(b), 1.0 / (3.0 * len(b))) for b in src_blocks]
        )
        w_group_src = np.concatenate([val_neg_group_w[d] for d in src_doms])

        for n, mode, ms, ss in itertools.product(
            HIGH_BUDGETS, MODES, MODEL_SEEDS, SUPPORT_SEEDS
        ):
            folder = (
                adaptation_root
                / f"{target}/n{n}/{mode}/ckpt{ms}_support{ss}_adapt{ms}"
            )
            res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            ckpt = torch.load(
                folder / "adapted_checkpoint.pt",
                map_location=device,
                weights_only=True,
            )
            model = ERM(
                in_dim=int(ckpt["in_dim"]),
                n_classes=int(ckpt["n_classes"]),
                hparams=ckpt["hparams"],
                class_weights_per_domain={},
                device=device,
            )
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()

            src_logits = predict_logits_batched(model, src_X_cat, device=device)
            # Softmax class-1 probabilities in float64
            z_shift = src_logits.astype(np.float64) - src_logits.astype(
                np.float64
            ).max(axis=1, keepdims=True)
            exp_z = np.exp(z_shift)
            src_probs = exp_z[:, 1] / exp_z.sum(axis=1)

            with np.load(folder / "predictions.npz") as z:
                te_logits = z["target_eval_logits"].astype(np.float64)
                te_scores = z["target_eval_scores"].astype(np.float64)
                te_y = z["target_eval_labels"].astype(np.int64)
            te_margin = te_logits[:, 1] - te_logits[:, 0]

            pdom = res["deployment"]["source_worst_domain"]["fpr_0.01"][
                "per_domain_selection"
            ]
            per_src_taus = [float(v["threshold"]) for v in pdom.values()]
            tau_pool = float(
                res["deployment"]["source_pooled"]["fpr_0.01"]["selection"][
                    "threshold"
                ]
            )
            tau_eqdom = select_weighted_fpr_cutoff(src_probs, w_equal_dom, 0.01)
            tau_grpsrc = select_weighted_fpr_cutoff(src_probs, w_group_src, 0.01)
            tau_medsrc = float(np.median(per_src_taus))
            tau_worstsrc = float(np.max(per_src_taus))

            ev_pool = metrics_at_fixed_threshold(te_y, te_scores, tau_pool)
            ev_eq = metrics_at_fixed_threshold(te_y, te_scores, tau_eqdom)
            ev_grp = metrics_at_fixed_threshold(te_y, te_scores, tau_grpsrc)
            ev_med = metrics_at_fixed_threshold(te_y, te_scores, tau_medsrc)
            ev_wst = metrics_at_fixed_threshold(te_y, te_scores, tau_worstsrc)

            pol_rows.append(
                dict(
                    target=target,
                    n_labeled=n,
                    mode=mode,
                    checkpoint_seed=ms,
                    support_seed=ss,
                    auroc_row=float(res["target_fixed_test"]["auroc"]),
                    auroc_group=float(res["target_fixed_test"]["unique_auroc"]),
                    oracle_tpr_fpr001=oracle_test_tpr_at_fpr(te_y, te_scores, 0.001),
                    oracle_tpr_fpr01=oracle_test_tpr_at_fpr(te_y, te_scores, 0.01),
                    oracle_tpr_fpr05=oracle_test_tpr_at_fpr(te_y, te_scores, 0.05),
                    pauroc_fpr05=float(
                        roc_auc_score(te_y, te_scores, max_fpr=0.05)
                    ),
                    pooled_fpr=ev_pool["fpr"],
                    pooled_tpr=ev_pool["tpr"],
                    equal_domain_cutoff=tau_eqdom,
                    equal_domain_fpr=ev_eq["fpr"],
                    equal_domain_tpr=ev_eq["tpr"],
                    group_source_cutoff=tau_grpsrc,
                    group_source_fpr=ev_grp["fpr"],
                    group_source_tpr=ev_grp["tpr"],
                    median_source_cutoff=tau_medsrc,
                    median_source_fpr=ev_med["fpr"],
                    median_source_tpr=ev_med["tpr"],
                    worst_source_cutoff=tau_worstsrc,
                    worst_source_fpr=ev_wst["fpr"],
                    worst_source_tpr=ev_wst["tpr"],
                )
            )

            # Target calibration on raw logit differences z1 - z0
            cal_idx = cal_indices[f"calibration__{target}_{n}_{ss}"]
            check_groups(cal_idx, train_idx, test_idx, gids)
            cal_logits = predict_logits_batched(
                model, features[cal_idx], device=device
            ).astype(np.float64)
            cal_margin = cal_logits[:, 1] - cal_logits[:, 0]
            for nc in (100, 500):
                ix = cal_idx[:nc]
                cm = cal_margin[:nc]
                neg_cm = cm[labels[ix] == 0]
                lsel = select_threshold_at_max_fpr(
                    np.zeros(len(neg_cm), dtype=np.int64), neg_cm, 0.01
                )
                leval = metrics_at_fixed_threshold(
                    te_y, te_margin, lsel["threshold"]
                )
                cal_logit_rows.append(
                    dict(
                        target=target,
                        n_labeled=n,
                        mode=mode,
                        checkpoint_seed=ms,
                        support_seed=ss,
                        n_calibration=nc,
                        calibration_benign=int(len(neg_cm)),
                        logit_cutoff=float(lsel["threshold"]),
                        logit_fpr=float(leval["fpr"]),
                        logit_tpr=float(leval["tpr"]),
                        logit_passes=bool(
                            leval["fpr"] <= 0.05 and leval["tpr"] >= 0.20
                        ),
                    )
                )
        print(f"RQ4 extended {target}: completed 120 checkpoints", flush=True)

    df_pol = pd.DataFrame(pol_rows)
    df_cal_l = pd.DataFrame(cal_logit_rows)
    df_pol.to_csv(out / "rq4_oracle_and_source_policies.csv", index=False)
    df_cal_l.to_csv(out / "rq4_calibration_logit.csv", index=False)
    return df_pol, df_cal_l


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "DATA/nfv2_processed")
    p.add_argument(
        "--stage3-root",
        type=Path,
        default=ROOT / "RESULTS/reruns/stage3",
    )
    p.add_argument(
        "--adaptation-root",
        type=Path,
        default=ROOT / "RESULTS/reruns/adaptation",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "RESULTS/reruns/extended_controls",
    )
    p.add_argument(
        "--only",
        choices=("all", "qtransport-controls", "staircase-rq1", "rq4-only"),
        default="all",
        help="Optionally run a single deterministic sub-derivation.",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Torch device for the RQ4 derivation (default: cuda if available, else cpu).",
    )
    args = p.parse_args()
    out = output_directory(args.output_dir)
    if args.only in ("all", "qtransport-controls"):
        derive_qtransport_controls(args.data_dir, out)
    if args.only in ("all", "staircase-rq1"):
        derive_staircase_and_rq1_test(args.data_dir, args.stage3_root, out)
    if args.only in ("all", "rq4-only"):
        device = args.device
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        derive_rq4_extended(args.data_dir, args.adaptation_root, out, device)
    print(f"Extended control CSVs ({args.only}) written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
