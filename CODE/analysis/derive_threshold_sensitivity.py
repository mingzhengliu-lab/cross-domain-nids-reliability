"""Derive condition-level RQ4 threshold-policy and calibration sensitivity CSVs.

Recomputes the 720-row threshold-policy table (rq4_threshold_policies.csv) and
the 960-row target-calibration saturation/reweighting table
(calibration_saturation_weighting.csv) directly from saved adaptation records,
frozen checkpoints, test logits, processed NFv2 splits, and fixed calibration
group indices. No model training or hyperparameter search is performed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "CODE/common")]

from nidsbed.adaptation import model_state_hashes
from nidsbed.algorithms.erm import ERM
from nidsbed.calibration import scores_from_logits
from nidsbed.data_utils import load_domain_split
from nidsbed.datasets import LODODataLoader
from nidsbed.model_selection import (
    metrics_at_fixed_threshold,
    predict_logits_batched,
    select_threshold_at_max_fpr,
)
from CODE.analysis.output_paths import output_directory
from CODE.analysis import rq4_inputs
from CODE.experiment_sensitivity.common import check_groups, group_weights, load_indices

TARGETS = ("bot", "cic", "ton", "unsw")
LOW_BUDGETS = (10, 20)
HIGH_BUDGETS = (50, 100, 500, 1000)
MODES = ("full_ft", "target_only")
MODEL_SEEDS = (2026, 2027, 2028)
SUPPORT_SEEDS = (11, 23, 37, 53, 71)


def derive(
    data_dir: Path,
    low_budget_root: Path,
    adaptation_root: Path,
    output_dir: Path,
    calibration_cache_root: Path | None = None,
    device: str = "cpu",
    coordinate_rows: Path = rq4_inputs.COORDINATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = output_directory(output_dir)
    coord_idx = rq4_inputs.read_grid(coordinate_rows, TARGETS, LOW_BUDGETS + HIGH_BUDGETS,
                                     MODES, MODEL_SEEDS, SUPPORT_SEEDS)
    cal_indices = load_indices(data_dir)

    policy_rows: list[dict] = []
    cal_rows: list[dict] = []

    for target in TARGETS:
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
        test_weights = group_weights(gids[test_idx])
        train_group_counts = np.bincount(
            gids[train_idx], minlength=int(gids.max()) + 1
        )
        src_val_neg_X = np.concatenate(
            [
                loader._val[d][0][loader._val[d][1] == 0]
                for d in loader.source_domains
            ],
            axis=0,
        )
        src_val_neg_zeros = np.zeros(len(src_val_neg_X), dtype=np.int64)

        for n in LOW_BUDGETS + HIGH_BUDGETS:
            for mode, ms, ss in itertools.product(MODES, MODEL_SEEDS, SUPPORT_SEEDS):
                pub = coord_idx.loc[(target, n, mode, ms, ss)]
                if n in LOW_BUDGETS:
                    folder = (
                        low_budget_root
                        / f"{target}/n{n}/{mode}/ckpt{ms}_support{ss}"
                    )
                    res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                    dep = res["deployment"]["fpr_0.01"]["row"]
                    sel, tgt = dep["selection"], dep["target"]
                    src_cut = float(sel["threshold"])
                    rq4_inputs.require_values(pub, {
                        "auroc_row": res["target_fixed_test"]["auroc"],
                        "auroc_group": res["target_fixed_test"]["unique_auroc"],
                        "source_threshold_fpr_row": tgt["fpr"],
                        "source_threshold_tpr_row": tgt["tpr"],
                    })
                    policy_rows.append(
                        dict(
                            target=target,
                            n_labeled=n,
                            mode=mode,
                            checkpoint_seed=ms,
                            support_seed=ss,
                            result_sha256=rq4_inputs.sha256(folder / "result.json"),
                            source_checkpoint_sha256=res["source_schedule"]["checkpoint_sha256"],
                            source_cutoff=src_cut,
                            saturated=bool(src_cut > 1.0),
                            source_fpr=float(tgt["fpr"]),
                            source_tpr=float(tgt["tpr"]),
                            source_benign=int(sel["n_reference_negative"]),
                            source_allowed_fp=int(sel["allowed_false_positives"]),
                            published_row_auc=float(pub["auroc_row"]),
                            published_group_auc=float(pub["auroc_group"]),
                            support_benign=np.nan,
                            support_allowed_fp=np.nan,
                            support_fpr=np.nan,
                            support_tpr=np.nan,
                            support_cutoff=np.nan,
                            margin_cutoff=np.nan,
                            margin_fpr=np.nan,
                            margin_tpr=np.nan,
                            margin_row_auc=np.nan,
                            margin_group_auc=np.nan,
                        )
                    )
                    continue

                folder = (
                    adaptation_root
                    / f"{target}/n{n}/{mode}/ckpt{ms}_support{ss}_adapt{ms}"
                )
                res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                if res["status"] != "success":
                    raise ValueError(f"Unsuccessful run: {folder}")
                sp = res["deployment"]["source_pooled"]["fpr_0.01"]
                rq4_inputs.require_values(pub, {
                    "auroc_row": res["target_fixed_test"]["auroc"],
                    "auroc_group": res["target_fixed_test"]["unique_auroc"],
                    "source_threshold_fpr_row": sp["target_fixed_test"]["fpr"],
                    "source_threshold_tpr_row": sp["target_fixed_test"]["tpr"],
                })
                sv = res["deployment"]["support_val"]["fpr_0.01"]
                src_cut = float(sp["selection"]["threshold"])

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
                if model_state_hashes(model) != res["state_hashes"]["final"]:
                    raise ValueError(f"Checkpoint hash mismatch: {folder}")

                src_logits = predict_logits_batched(
                    model, src_val_neg_X, device=device
                )
                src_margin = src_logits[:, 1].astype(np.float64) - src_logits[
                    :, 0
                ].astype(np.float64)
                msel = select_threshold_at_max_fpr(src_val_neg_zeros, src_margin, 0.01)

                with np.load(folder / "predictions.npz") as z:
                    te_logits = z["target_eval_logits"]
                    te_scores = z["target_eval_scores"].astype(np.float64)
                    te_labels = z["target_eval_labels"].astype(np.int64)
                if not np.array_equal(te_labels, labels[test_idx]):
                    raise ValueError(f"Target test label order mismatch: {folder}")
                te_margin = te_logits[:, 1].astype(np.float64) - te_logits[
                    :, 0
                ].astype(np.float64)
                meval = metrics_at_fixed_threshold(
                    te_labels, te_margin, msel["threshold"]
                )

                policy_rows.append(
                    dict(
                        target=target,
                        n_labeled=n,
                        mode=mode,
                        checkpoint_seed=ms,
                        support_seed=ss,
                        result_sha256=rq4_inputs.sha256(folder / "result.json"),
                        source_checkpoint_sha256=res["checkpoint_sha256"],
                        source_cutoff=src_cut,
                        saturated=bool(src_cut > 1.0),
                        source_fpr=float(sp["target_fixed_test"]["fpr"]),
                        source_tpr=float(sp["target_fixed_test"]["tpr"]),
                        source_benign=int(sp["selection"]["n_reference_negative"]),
                        source_allowed_fp=int(
                            sp["selection"]["allowed_false_positives"]
                        ),
                        published_row_auc=float(pub["auroc_row"]),
                        published_group_auc=float(pub["auroc_group"]),
                        support_benign=int(sv["selection"]["n_reference_negative"]),
                        support_allowed_fp=int(
                            sv["selection"]["allowed_false_positives"]
                        ),
                        support_fpr=float(sv["target_fixed_test"]["fpr"]),
                        support_tpr=float(sv["target_fixed_test"]["tpr"]),
                        support_cutoff=float(sv["selection"]["threshold"]),
                        margin_cutoff=float(msel["threshold"]),
                        margin_fpr=float(meval["fpr"]),
                        margin_tpr=float(meval["tpr"]),
                        margin_row_auc=float(roc_auc_score(te_labels, te_margin)),
                        margin_group_auc=float(
                            roc_auc_score(
                                te_labels, te_margin, sample_weight=test_weights
                            )
                        ),
                    )
                )

                with np.load(folder / "support_split.npz") as z:
                    support_idx = z["selected_indices"]
                cache_npz = (
                    calibration_cache_root
                    / target
                    / f"n{n}_{mode}_{ms}_{ss}.0.npz"
                    if calibration_cache_root is not None
                    else None
                )
                if cache_npz is not None and cache_npz.is_file():
                    with np.load(cache_npz) as cz:
                        cal_idx = cz["calibration_idx"].astype(np.int64)
                        cal_scores = cz["calibration_scores"].astype(np.float64)
                else:
                    cal_idx = cal_indices[f"calibration__{target}_{n}_{ss}"]
                    cal_scores = scores_from_logits(
                        predict_logits_batched(model, features[cal_idx], device=device),
                        temperature=1.0,
                    )
                check_groups(cal_idx, train_idx, test_idx, gids)
                if np.intersect1d(gids[cal_idx], gids[support_idx]).size:
                    raise ValueError(f"Calibration overlaps support groups: {folder}")

                for nc in (100, 500):
                    ix = cal_idx[:nc]
                    sc = np.asarray(cal_scores[:nc], dtype=np.float64)
                    neg_mask = labels[ix] == 0
                    neg_ix = ix[neg_mask]
                    neg_sc = sc[neg_mask]
                    n_ben = int(len(neg_sc))
                    k_val = int(np.floor(0.01 * n_ben + 1e-12))

                    gsel = select_threshold_at_max_fpr(
                        np.zeros(n_ben, dtype=np.int64), neg_sc, 0.01
                    )
                    geval = metrics_at_fixed_threshold(
                        te_labels, te_scores, gsel["threshold"]
                    )

                    mult = train_group_counts[gids[neg_ix]]
                    rep_sc = np.repeat(neg_sc, mult)
                    wsel = select_threshold_at_max_fpr(
                        np.zeros(len(rep_sc), dtype=np.int64), rep_sc, 0.01
                    )
                    weval = metrics_at_fixed_threshold(
                        te_labels, te_scores, wsel["threshold"]
                    )

                    cal_rows.append(
                        dict(
                            target=target,
                            n_labeled=n,
                            mode=mode,
                            checkpoint_seed=ms,
                            support_seed=ss,
                            n_calibration=nc,
                            highest=float(neg_sc.max()),
                            ones=int((neg_sc == 1.0).sum()),
                            k=k_val,
                            group_cutoff=float(gsel["threshold"]),
                            group_fpr=float(geval["fpr"]),
                            group_tpr=float(geval["tpr"]),
                            group_passes=bool(
                                geval["fpr"] <= 0.05 and geval["tpr"] >= 0.20
                            ),
                            weighted_cutoff=float(wsel["threshold"]),
                            weighted_fpr=float(weval["fpr"]),
                            weighted_tpr=float(weval["tpr"]),
                            weighted_passes=bool(
                                weval["fpr"] <= 0.05 and weval["tpr"] >= 0.20
                            ),
                            calibration_benign=n_ben,
                        )
                    )

        print(f"{target}: threshold policies and calibration controls complete", flush=True)

    df_pol = pd.DataFrame(policy_rows)
    for int_col in ("support_benign", "support_allowed_fp"):
        df_pol[int_col] = df_pol[int_col].astype("Int64")
    df_cal = pd.DataFrame(cal_rows)

    df_pol.to_csv(out / "rq4_threshold_policies.csv", index=False)
    df_cal.to_csv(out / "calibration_saturation_weighting.csv", index=False)
    print(f"Wrote {out / 'rq4_threshold_policies.csv'} ({len(df_pol)} rows)")
    print(f"Wrote {out / 'calibration_saturation_weighting.csv'} ({len(df_cal)} rows)")
    return df_pol, df_cal


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "DATA/nfv2_processed")
    p.add_argument(
        "--low-budget-root",
        type=Path,
        default=ROOT / "RESULTS/reruns/low_budget",
    )
    p.add_argument(
        "--adaptation-root",
        type=Path,
        default=ROOT / "RESULTS/reruns/adaptation",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "RESULTS/reruns/threshold_sensitivity",
    )
    p.add_argument(
        "--calibration-cache-root",
        type=Path,
        default=None,
        help="Optional saved calibration_indices directory from target-calibration run.",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--coordinate-rows", type=Path, default=rq4_inputs.COORDINATES,
                   help="Coordinate rows from deployment-summary for these runs.")
    args = p.parse_args()
    derive(
        data_dir=args.data_dir,
        low_budget_root=args.low_budget_root,
        adaptation_root=args.adaptation_root,
        output_dir=args.output_dir,
        calibration_cache_root=args.calibration_cache_root,
        device=args.device,
        coordinate_rows=args.coordinate_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
