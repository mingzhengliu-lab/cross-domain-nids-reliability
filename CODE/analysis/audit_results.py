"""Verify archived experiment grids, seed aggregations, split isolation, and operating metrics.

Runs directly on RESULTS_PAPER/ without raw traffic arrays, model checkpoints, or GPUs.
Pass --rq4-bundle PATH (using the companion GitHub Release asset rq4_n50_audit_bundle.npz)
to independently recompute all 480 N>=50 RQ4 test AUROCs, low-FPR ROC-oracle points,
5,000-resample EDG-block bootstrap intervals, source-threshold policies, and target
benign logit-difference calibration results from EDG-indexed scores and labels.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from CODE.analysis.paper_results import (
    ROOT, RQ1, RQ2, Q, CONTROL, STAIR, DEPLOY, SENS,
    DOMAINS, METHODS, SEEDS, SUPPORT_SEEDS, read_json, rq1,
    q_coordinates, q_pairs, staircase, deployment, gates,
)
from CODE.analysis.roc_oracle import (
    bootstrap_admissible_counts,
    oracle_test_tpr_at_fpr,
    select_weighted_fpr_cutoff,
    weighted_tpr_at_fpr,
)

CHECKS = []


def check(name, condition, details=None):
    CHECKS.append(dict(name=name, passed=bool(condition), details=details))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_archived_records():
    archive = ROOT / "RESULTS_PAPER"
    expected = {}
    lines = (archive / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        entry = re.fullmatch(r"([0-9a-f]{64})  (.+\.(?:csv|json))", line)
        if entry is None:
            raise ValueError(f"Malformed SHA256SUMS entry at line {number}")
        digest, name = entry.groups()
        if name in expected:
            raise ValueError(f"Duplicate SHA256SUMS entry at line {number}: {name}")
        expected[name] = digest
    if not expected:
        raise ValueError("SHA256SUMS contains no entries")

    actual = {
        p.relative_to(archive).as_posix(): p
        for p in archive.rglob("*")
        if p.is_file() and p.suffix in {".csv", ".json"}
    }
    differences = {
        "missing": sorted(expected.keys() - actual.keys()),
        "unlisted": sorted(actual.keys() - expected.keys()),
        "changed": sorted(name for name in expected.keys() & actual.keys() if sha(actual[name]) != expected[name]),
    }
    passed = not any(differences.values())
    check(
        f"Archive: all {len(expected)} CSV and JSON records match SHA256SUMS",
        passed,
        None if passed else differences,
    )


def grid(frame, columns, values):
    actual = list(frame[columns].itertuples(index=False, name=None))
    return len(actual) == len(set(actual)) and set(actual) == set(itertools.product(*values))


def close(left, right, atol=1e-8):
    return np.allclose(left, right, atol=atol, rtol=1e-9, equal_nan=True)


def verify_rq1():
    d = rq1()
    check("RQ1: 28 unique method/target conditions", grid(d, ["method", "target"], [METHODS, DOMAINS]))
    errors = []
    pairs = {
        "in_auroc": "in_auroc",
        "cross_auroc": "cross_auroc",
        "cross_unique_auroc": "cross_unique_auroc",
        "cross_auprc": "cross_auprc",
    }
    for row in d.itertuples():
        records = [read_json(RQ1 / f"per_cell/{row.method}_{row.target}/seed{s}.json") for s in (2026, 2027, 2028)]
        for s, record in zip((2026, 2027, 2028), records):
            if not (record["status"] == "success" and record["seed"] == s and record["target"] == row.target and record["method"] == row.method):
                errors.append(f"{row.method}/{row.target}/{s}: invalid coordinate")
        for col, key in pairs.items():
            a = np.array([r[key] for r in records])
            if not close([a.mean(), a.std(ddof=1)], [getattr(row, col + "_mean"), getattr(row, col + "_std")]):
                errors.append(f"{row.method}/{row.target}/{col}: aggregation differs")
    check("RQ1: means and sample SDs match 84 per-seed records", not errors, errors)
    check(
        "RQ1: macro averages and below-chance counts",
        close(
            [d.in_auroc_mean.mean(), d.cross_auroc_mean.mean(), d.cross_unique_auroc_mean.mean()],
            [0.9464881817, 0.3348898170, 0.3846439895],
            atol=1e-6,
        )
        and (d.cross_auroc_mean < 0.5).sum() == 22
        and (d.cross_unique_auroc_mean < 0.5).sum() == 20,
    )
    cache = pd.read_csv(SENS / "rq1_cache_metrics.csv")
    check("RQ1: 84 cached target score coordinates", grid(cache, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)]))
    means = cache.groupby(["method", "target"]).target_group_auroc.mean()
    expected = d.set_index(["method", "target"]).cross_unique_auroc_mean
    check("RQ1: cached group AUROC matches main matrix", close(means.reindex(expected.index), expected))

    source_overlap = pd.read_csv(SENS / "source_internal_overlap.csv")
    source_sensitivity = pd.read_csv(SENS / "source_internal_sensitivity.csv")
    check(
        "RQ1: pooled-source overlap and 84 exclusion coordinates complete",
        grid(source_overlap, ["target"], [DOMAINS])
        and grid(source_sensitivity, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)])
        and (source_overlap.overlapping_rows < source_overlap.source_test_rows).all(),
    )
    idx = ["method", "target", "seed"]
    source_metrics = ["source_row_auroc", "source_group_auroc"]
    recorded = cache.set_index(idx)[source_metrics]
    recomputed = source_sensitivity.set_index(idx)[source_metrics].reindex(recorded.index)
    check(
        "RQ1: source overlap exclusion preserves source-internal AUROC",
        close(recomputed, recorded)
        and close(
            source_sensitivity[["excluded_source_row_auroc", "excluded_source_group_auroc"]].mean(),
            [0.9698623543, 0.9704054667],
            atol=1e-8,
        ),
    )

    rq1_ft = pd.read_csv(SENS / "rq1_fixed_test_split.csv")
    ft_m = rq1_ft.groupby(["method", "target"])[["retained_row_auroc", "retained_group_auroc", "test_row_auroc", "test_group_auroc"]].mean()
    ref_d = d.set_index(["method", "target"]).reindex(ft_m.index)
    check(
        "RQ1: fixed 10% test-partition evaluation aligns with retained baselines",
        grid(rq1_ft, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)])
        and close(ft_m[["retained_row_auroc", "retained_group_auroc"]], ref_d[["cross_auroc_mean", "cross_unique_auroc_mean"]], atol=1e-7)
        and close([ft_m.test_row_auroc.mean(), ft_m.test_group_auroc.mean()], [0.3393331893, 0.3885973843], atol=1e-6)
        and int((ft_m.test_row_auroc < 0.5).sum()) == 20
        and int((ft_m.test_group_auroc < 0.5).sum()) == 20,
    )

    rq1_aud = pd.read_csv(SENS / "rq1_fishr_and_auprc_audit.csv")
    act80 = rq1_aud[rq1_aud.penalty_active]
    check(
        "RQ1: 84-run stopping-step, regularization-activation, and AUPRC records verified",
        grid(rq1_aud, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)])
        and len(act80) == 80
        and set(rq1_aud.loc[~rq1_aud.penalty_active, "method"]) == {"fishr"}
        and close(rq1_aud.groupby(["method", "target"]).target_row_auprc.mean().reindex(ref_d.index), ref_d.cross_auprc_mean, atol=1e-6),
    )

    dg_hpo = pd.read_csv(SENS / "dg_hpo20_sensitivity.csv")
    hpo448 = pd.read_csv(SENS / "stage3_hpo_search_448.csv")
    hpo_cfg = hpo448.groupby(["method", "target", "hp_id"], as_index=False)[
        ["val_auroc_macro", "val_unique_auroc_macro", "cross_auroc", "cross_unique_auroc"]
    ].mean()
    unsw_bot_cfg = hpo_cfg[hpo_cfg.target.isin(("unsw", "bot"))]
    oracle_cell = hpo_cfg.groupby(["method", "target"]).cross_unique_auroc.max()
    row_win = hpo_cfg.sort_values(["val_auroc_macro", "hp_id"], ascending=[False, True]).groupby(["method", "target"], as_index=False).first()
    edg_win = hpo_cfg.sort_values(["val_unique_auroc_macro", "hp_id"], ascending=[False, True]).groupby(["method", "target"], as_index=False).first()
    win_cmp = row_win.merge(edg_win, on=["method", "target"], suffixes=("_row", "_edg"))
    ton_src_cmp = win_cmp[win_cmp.target != "ton"]
    check(
        "RQ1: 448-run HPO archive, EDG-weighted validation selector parity (20/21 ToN-source, 25/28 overall), and 20-config sensitivity verified",
        grid(dg_hpo, ["method", "target"], [METHODS, DOMAINS])
        and grid(hpo448, ["method", "target", "hp_id", "search_seed"], [METHODS, DOMAINS, range(8), (42, 123)])
        and int(dg_hpo.has_hpo20.sum()) == 6
        and len(unsw_bot_cfg) == 112
        and (unsw_bot_cfg.cross_unique_auroc < 0.5).all()
        and close(float(oracle_cell.mean()), 0.4450, atol=5e-4)
        and close(float(dg_hpo.hpo8_spearman_val_vs_target_group.mean()), -0.196, atol=1e-3)
        and int((win_cmp.hp_id_row == win_cmp.hp_id_edg).sum()) == 25
        and int((ton_src_cmp.hp_id_row == ton_src_cmp.hp_id_edg).sum()) == 20
        and int((edg_win.cross_unique_auroc < 0.5).sum()) == 20,
    )


def verify_rq2():
    family_root = RQ2 / "model_family_controls"
    d = pd.read_csv(family_root / "comparison/baseline_results.csv")
    methods = ("logreg", "histgb", "extratrees", "lightgbm", "mahalanobis", "iforest", "autoencoder", "deep_svdd")
    check("RQ2: 32 model-family conditions with three seeds each", grid(d, ["method", "target"], [methods, DOMAINS]) and d.n_seeds.eq(3).all())
    summary = pd.read_csv(family_root / "model_family_summary.csv").set_index("method")
    names = {"HistGB": "HistGradientBoosting", "IForest": "IsolationForest", "AutoEncoder": "Autoencoder"}
    means = d.groupby("method_display")[["row_auroc_mean", "group_auroc_mean"]].mean().rename(index=names)
    counts = d.assign(row_below=d.row_auroc_mean < 0.5, group_below=d.group_auroc_mean < 0.5).groupby("method_display")[["row_below", "group_below"]].sum().rename(index=names)
    check(
        "RQ2: model-family macro means and below-chance counts match summary",
        close(means.reindex(summary.index), summary[["row_mean_auroc", "group_mean_auroc"]], atol=5e-5)
        and close(counts.reindex(summary.index), summary[["row_below_0p5", "group_below_0p5"]]),
    )
    traditional = d[d.category == "traditional"]
    anomaly = d[d.category == "anomaly"]
    seed_metrics = pd.read_csv(family_root / "traditional_supervised/tabular_seed_metrics.csv")
    raw = pd.read_csv(family_root / "traditional_supervised/tabular_raw.csv")
    check(
        "RQ2: supervised tabular summaries match 48 seed records",
        grid(seed_metrics, ["method", "target", "seed"], [methods[:4], DOMAINS, (2026, 2027, 2028)])
        and grid(raw, ["method", "target"], [methods[:4], DOMAINS])
        and close(
            raw.set_index(["method", "target"]).cross_auroc_mean.reindex(traditional.set_index(["method", "target"]).index),
            traditional.row_auroc_mean,
        )
        and (traditional.group_auroc_mean < 0.5).sum() == 8
        and (anomaly.group_auroc_mean < 0.5).sum() == 8,
    )

    root = RQ2 / "domain_fingerprint_priorshift"
    domain = pd.read_csv(root / "domain_rows.csv").query("representation=='raw39' and task=='all' and model=='logreg'")
    model = pd.read_csv(root / "model_rows.csv").query("representation=='raw39'")
    check(
        "RQ2: domain-fingerprint and independent ERM coordinates complete",
        grid(domain, ["outer_target", "seed"], [DOMAINS, (2026, 2027, 2028)])
        and grid(model, ["outer_target", "seed"], [DOMAINS, (2026, 2027, 2028)]),
    )

    structure = pd.read_csv(SENS / "data_structure.csv").set_index("target")
    prior = read_json(root / "prior_shift_correlation.json")
    results = rq1()
    errors = []
    for coordinate, numerator, denominator in (("row", "n_attack_rows", "n_rows"), ("group", "n_attack_groups", "n_groups")):
        rate = structure[numerator] / structure[denominator]
        recorded = prior[f"domain_attack_rates_{coordinate}_level_full_data"]
        if not close(rate, [recorded[t] for t in rate.index]):
            errors.append(f"{coordinate}: prior population mismatch")
        x = results.target.map({t: rate[t] - rate.drop(t).mean() for t in DOMAINS})
        for ycoordinate, column in [("row", "cross_auroc_mean"), ("group", "cross_unique_auroc_mean")]:
            r = np.corrcoef(x, results[column])[0, 1]
            saved = prior["coordinate_sensitivity"][f"x_{coordinate}__y_{ycoordinate}"]
            if not close([r, r * r], [saved["cell_r"], saved["cell_r_squared"]]):
                errors.append(f"{coordinate}/{ycoordinate}: correlation mismatch")
    if any(not (ROOT / p["path"]).is_file() or sha(ROOT / p["path"]) != p["sha256"] for p in prior["inputs"]):
        errors.append("prior input hash mismatch")
    check("RQ2: attack-prevalence shift correlations match archived records", not errors, errors)

    coarse = pd.read_csv(SENS / "coarsened_cluster_and_conflict_audit.csv")
    sp_bud = pd.read_csv(SENS / "split_prevalence_and_benign_budget.csv")
    cb_aud = pd.read_csv(SENS / "coarse_blind_and_test_split_audit.csv")
    check(
        "RQ2: coarsened behavioral-cluster and 16-partition split budgets verified",
        grid(coarse, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)])
        and grid(sp_bud, ["target", "partition"], [DOMAINS, ("train", "val", "test", "retained")])
        and grid(cb_aud, ["method", "target", "seed"], [METHODS, DOMAINS, (2026, 2027, 2028)])
        and close(cb_aud.retained_coarse_log2_class_auroc, coarse.coarse_log2_auroc, atol=1e-12),
    )


def verify_rq3():
    d = q_coordinates()
    check("RQ3 Q-TRANSPORT: 108 nine-seed coordinates complete", grid(d, ["target", "seed", "method"], [DOMAINS, SEEDS, ("q_expert_median_inductive", "source_erm", "native78")]))
    q = pd.DataFrame(read_json(Q / "metrics_long.json"))
    c = pd.DataFrame(read_json(CONTROL / "metrics.json")).rename(columns={"source_seed": "seed"})
    a = q[q.method == "source_erm"].set_index(["target", "seed"])
    b = c[c.method == "native78_pooled"].set_index(["target", "seed"]).reindex(a.index)
    check(
        "RQ3 Q-TRANSPORT: source-LR aligns with matched pooled Native78 control",
        close(a[["row_auroc", "group_auroc", "row_auprc", "group_auprc"]], b[["row_auroc", "group_auroc", "row_auprc", "group_auprc"]], atol=1e-12),
    )
    bad = []
    for target, seed in itertools.product(DOMAINS, SEEDS):
        af = read_json(Q / f"per_cell/{target}_seed{seed}/prediction_freeze.json")
        bf = read_json(CONTROL / f"per_cell/{target}_seed{seed}/prediction_freeze.json")
        if af["target_labels_loaded"] or bf["target_labels_loaded"] or af["source_indices_sha256"] != bf["source_indices_sha256"]:
            bad.append(f"{target}/{seed}")
    check("RQ3 Q-TRANSPORT: all 36 paired source-index and label-isolation records agree", not bad, bad)

    qcdf = pd.read_csv(SENS / "qtransport_cdf_controls.csv")
    q_ref = q[q.method == "q_expert_median_inductive"].set_index(["target", "seed"])
    q_chk = qcdf[qcdf.method == "q_expert_median_inductive"].set_index(["target", "seed"]).reindex(q_ref.index)
    n_ref = c[c.method == "native78_expert_median"].set_index(["target", "seed"])
    n_chk = qcdf[qcdf.method == "per_source_native78"].set_index(["target", "seed"]).reindex(n_ref.index)
    s_chk = qcdf[qcdf.method == "q_source_cdf_only"].set_index(["target", "seed"]).reindex(q_ref.index)
    cdf_delta = (q_chk.group_auroc - s_chk.group_auroc).groupby("target").mean()
    check(
        "RQ3 Q-TRANSPORT: single-factor Q-Source-CDF and Target-Std controls verified",
        grid(qcdf, ["target", "seed", "method"], [DOMAINS, SEEDS, ("q_expert_median_inductive", "q_source_cdf_only", "per_source_native78", "target_std_native78")])
        and close(q_chk[["row_auroc", "group_auroc"]], q_ref[["row_auroc", "group_auroc"]], atol=1e-12)
        and close(n_chk[["row_auroc", "group_auroc"]], n_ref[["row_auroc", "group_auroc"]], atol=1e-12)
        and (cdf_delta.loc[["unsw", "cic"]] > 0).all()
        and (cdf_delta.loc[["bot", "ton"]] < 0).all(),
    )

    q12 = pd.read_csv(SENS / "qtransport_12seed_complete.csv")
    qprev = pd.read_csv(SENS / "qtransport_prevalence_sweep.csv")
    cshift = pd.read_csv(SENS / "conditional_shift_and_q_features.csv")
    all12 = (*SEEDS, 101, 202, 303)
    q12_9 = q12[(q12.seed_group == "primary_9") & (q12.method == "q_expert_median_inductive")].set_index(["target", "seed"]).reindex(q_ref.index)
    qp_emp = qprev[qprev.regime == "empirical_full"].set_index(["target", "seed"]).reindex(q_ref.index)
    check(
        "RQ3 Q-TRANSPORT: 12-seed archive, prevalence sweep, and 156-feature shift diagnostics verified",
        grid(q12, ["target", "seed", "method"], [DOMAINS, all12, ("q_expert_median_inductive", "q_source_cdf_only", "source_erm", "shared_native78", "per_source_native78", "per_source_native117")])
        and close(q12_9[["row_auroc", "group_auroc"]], q_ref[["row_auroc", "group_auroc"]], atol=1e-12)
        and len(qprev) == 252
        and close(qp_emp[["row_auroc", "group_auroc"]], q_ref[["row_auroc", "group_auroc"]], atol=1e-12)
        and len(cshift) == 156,
    )

    st = staircase()
    check(
        "RQ3 S0-S3: 240-coordinate staircase grid and stage macro means verified",
        grid(st, ["target", "n_labeled", "support_seed", "stage"], [DOMAINS, (20, 50, 100), SUPPORT_SEEDS, ("S0", "S1", "S2", "S3")])
        and (st.n_support_groups == st.n_labeled).all()
        and st[st.stage == "S0"].groupby("target").auroc_eval_group.nunique().eq(1).all()
        and close([st[st.stage == s].auroc_eval_group.mean() for s in ("S0", "S1", "S2", "S3")], [0.368446, 0.660164, 0.689228, 0.905700], atol=2e-6),
    )

    hp = pd.read_csv(SENS / "staircase_hidden_probes.csv")
    hh = pd.read_csv(SENS / "within_checkpoint_head_vs_hidden.csv")
    s25 = pd.read_csv(SENS / "staircase_25seed_and_passive.csv")
    skey = ["target", "n_labeled", "support_seed"]
    hp_64 = hp[hp.probe == "S2_hid64_erm"]
    erm2026 = hh[(hh.method == "erm") & (hh.model_seed == 2026)].set_index(skey).reindex(hp_64.set_index(skey).index)
    seeds25 = (*SUPPORT_SEEDS, *(101 + 7 * k for k in range(20)))
    check(
        "RQ3 S0-S3: 64-D/448-D backbone probes, 84-checkpoint head-vs-hidden, and 25-seed passive arrival verified",
        grid(hp, ["target", "n_labeled", "support_seed", "probe"], [DOMAINS, (20, 50, 100), SUPPORT_SEEDS, ("S2_scores7", "S2_hid64_erm", "S2_hid448_all7", "S3_features78", "S3_features78_plus_scores7")])
        and grid(hh, ["target", "method", "model_seed", "n_labeled", "support_seed"], [DOMAINS, METHODS, (2026, 2027, 2028), (20, 50, 100), SUPPORT_SEEDS])
        and close(erm2026.lr_hidden_64d_group_auroc, hp_64.set_index(skey).auroc_eval_group, atol=1e-9)
        and grid(s25, ["target", "sampling", "n_labeled", "support_seed"], [DOMAINS, ("balanced", "uniform_group", "row_arrival"), (20, 50, 100), seeds25]),
    )


def verify_rq4():
    d = deployment()
    raw = pd.read_csv(DEPLOY / "coordinate_rows.csv")
    expected = {(t, n, m) for t in DOMAINS for n in (10, 20, 50, 100, 500, 1000) for m in ("full_ft", "target_only")}
    expected.update((t, 0, "zero_shot") for t in DOMAINS)
    key = ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed"]
    check(
        "RQ4: 732 coordinates, 52 cells, and zero support/test group overlap",
        len(raw) == 732
        and len(d) == 52
        and set(d[["target", "n_labeled", "mode"]].itertuples(index=False, name=None)) == expected
        and not raw.duplicated(key).any()
        and raw.support_group_overlap.eq(0).all(),
    )
    metrics = ["auroc_row", "auroc_group", "source_threshold_fpr_row", "source_threshold_tpr_row", "alerts_per_million_row"]
    agg = raw.groupby(["target", "n_labeled", "mode"])[metrics].mean()
    target = d.set_index(["target", "n_labeled", "mode"]).reindex(agg.index)
    rates = pd.read_csv(SENS / "data_structure.csv").set_index("target").test_attack_rate
    pi = raw.target.map(rates)
    burden = 1e6 * (pi * raw.source_threshold_tpr_row + (1 - pi) * raw.source_threshold_fpr_row)
    g = gates(d)
    check(
        "RQ4: cell means, all-flow alert burden, and seed-averaged gate counts (5 ranking, 0 operating)",
        close(agg, target[[m + "_mean" for m in metrics]].to_numpy(), atol=1e-4)
        and close(burden, raw.alerts_per_million_row, atol=0.002)
        and len(g) == 13
        and g.rank_pass.sum() == 5
        and g.operating_pass.sum() == 0,
    )

    pol = pd.read_csv(SENS / "rq4_threshold_policies.csv")
    pol50 = pol[pol.n_labeled >= 50]
    set_key = ["n_labeled", "mode", "checkpoint_seed", "support_seed"]
    pub_q = pol50.assign(ok=(pol50.published_row_auc >= 0.7) & (pol50.published_group_auc >= 0.7)).groupby(set_key).ok.sum()
    qidx = pub_q[pub_q == 4].index
    ora = pd.read_csv(SENS / "rq4_oracle_and_source_policies.csv")
    csched = pd.read_csv(SENS / "rq4_consistent_schedule_ablation.csv")
    lowfpr = pd.read_csv(SENS / "rq4_low_fpr_roc_uncertainty.csv")
    tonedg = pd.read_csv(SENS / "ton_val_edg_threshold_audit.csv")
    qt_ft = tonedg.set_index(set_key).loc[qidx].reset_index()
    qt_ft = qt_ft[qt_ft["mode"] == "full_ft"]
    ft_pool_r = qt_ft.assign(ok=(qt_ft.pooled_prob_row_fpr <= 0.05) & (qt_ft.pooled_prob_row_tpr >= 0.2)).groupby(set_key).ok.sum()
    ft_hold_r = qt_ft.assign(ok=(qt_ft.holdout_src_prob_row_fpr <= 0.05) & (qt_ft.holdout_src_prob_row_tpr >= 0.2)).groupby(set_key).ok.sum()
    ft_hold_eq = qt_ft.assign(ok=(qt_ft.holdout_eq_edg_prob_row_fpr <= 0.05) & (qt_ft.holdout_eq_edg_prob_row_tpr >= 0.2)).groupby(set_key).ok.sum()
    check(
        "RQ4: 480-checkpoint low-FPR ROC bootstrap intervals, oracle policies, and held-out source calibration verified",
        grid(pol, key, [DOMAINS, (10, 20, 50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS])
        and len(qidx) == 80
        and grid(ora, key, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS])
        and grid(csched, ["target", "n_labeled", "checkpoint_seed", "support_seed"], [DOMAINS, (10, 20, 50, 100, 500, 1000), (2026, 2027, 2028), SUPPORT_SEEDS])
        and grid(lowfpr, key, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS])
        and np.isfinite(lowfpr.select_dtypes("number")).all().all()
        and (lowfpr.row_tpr_fpr01_ci_lo <= lowfpr.row_tpr_fpr01_ci_hi).all()
        and (lowfpr.edg_tpr_fpr01_ci_lo <= lowfpr.edg_tpr_fpr01_ci_hi).all()
        and grid(tonedg, key, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS])
        and int((ft_pool_r >= 3).sum()) == 2
        and int((ft_hold_r >= 3).sum()) == 1
        and int((ft_hold_eq >= 3).sum()) == 3,
    )


def _select_cutoff_order_stat(neg_scores: np.ndarray, max_fpr: float = 0.01, counts: np.ndarray | None = None) -> float:
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    if counts is None:
        n_neg = int(len(neg_scores))
        allowed_fp = int(np.floor(max_fpr * n_neg + 1e-12))
        ordered = np.sort(neg_scores)[::-1]
        if allowed_fp <= 0:
            return float(np.nextafter(ordered[0], np.inf))
        if allowed_fp >= n_neg:
            return float(ordered[-1])
        boundary = float(ordered[allowed_fp - 1])
        if int((neg_scores >= boundary).sum()) > allowed_fp:
            return float(np.nextafter(boundary, np.inf))
        return boundary
    cnt = np.asarray(counts, dtype=np.int64)
    keep = cnt > 0
    sc, cw = neg_scores[keep], cnt[keep]
    n_neg = int(cw.sum())
    allowed_fp = int(np.floor(max_fpr * n_neg + 1e-12))
    ord_i = np.argsort(-sc, kind="mergesort")
    sc_d, cw_d = sc[ord_i], cw[ord_i]
    if allowed_fp <= 0:
        return float(np.nextafter(sc_d[0], np.inf))
    if allowed_fp >= n_neg:
        return float(sc_d[-1])
    cum_c = np.cumsum(cw_d)
    pos = int(np.searchsorted(cum_c, allowed_fp, side="left"))
    boundary = float(sc_d[pos])
    if int(cw[sc >= boundary].sum()) > allowed_fp:
        return float(np.nextafter(boundary, np.inf))
    return boundary


def verify_rq4_bundle(bundle_path: Path, n_boot: int = 5000):
    """Independently recompute RQ4 AUROCs, ROC-oracle TPRs, 5,000-resample bootstrap CIs, and threshold policies."""
    pol = pd.read_csv(SENS / "rq4_threshold_policies.csv", float_precision="round_trip").set_index(
        ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed"]
    )
    lowfpr = pd.read_csv(SENS / "rq4_low_fpr_roc_uncertainty.csv", float_precision="round_trip").set_index(
        ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed"]
    )
    tonedg = pd.read_csv(SENS / "ton_val_edg_threshold_audit.csv", float_precision="round_trip").set_index(
        ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed"]
    )
    calprob = pd.concat(
        [pd.read_csv(SENS / f"calibration_{t}.csv", float_precision="round_trip") for t in DOMAINS],
        ignore_index=True,
    ).set_index(["target", "n_labeled", "mode", "model_seed", "support_seed", "n_calibration"])
    callog = pd.read_csv(SENS / "rq4_calibration_logit.csv", float_precision="round_trip").set_index(
        ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed", "n_calibration"]
    )

    with np.load(bundle_path) as z:
        n_lab = z["run_n_labeled"].astype(int)
        is_ft = z["run_is_full_ft"].astype(bool)
        c_seeds = z["run_checkpoint_seed"].astype(int)
        s_seeds = z["run_support_seed"].astype(int)

        auc_err = 0.0
        roc_err = 0.0
        boot_err = 0.0
        src_err = 0.0
        cal_err = 0.0
        cpu_prob_cal_passes = 0

        for target in DOMAINS:
            u_gids = z[f"{target}_test_edg_id"]
            te_inv = z[f"{target}_test_row_edg_inv"].astype(np.int64)
            te_y = z[f"{target}_test_row_y"].astype(np.int64)
            te_log_all = z[f"{target}_test_row_logits"]
            te_prb_all = z[f"{target}_test_row_prob"]
            sv_mult = z[f"{target}_srcval_mult"].astype(np.int64)
            sv_ton = z[f"{target}_srcval_is_ton"].astype(bool)
            sv_log_all = z[f"{target}_srcval_logits"]
            sv_prb_all = z[f"{target}_srcval_prob"]
            sh_mult = z[f"{target}_srchold_mult"].astype(np.int64)
            sh_log_all = z[f"{target}_srchold_logits"]
            sh_prb_all = z[f"{target}_srchold_prob"]
            tc_log_all = z[f"{target}_tgtcal500_logits"]
            tc_prb_all = z[f"{target}_tgtcal500_prob"]
            tc_y_all = z[f"{target}_tgtcal500_y"].astype(np.int64)

            n_te_edgs = len(u_gids)
            mult_te_i = np.bincount(te_inv, minlength=n_te_edgs).astype(np.int64)
            mult_te = mult_te_i.astype(np.float64)
            row_w = 1.0 / mult_te[te_inv]
            g_y = (np.bincount(te_inv, weights=te_y, minlength=n_te_edgs) / mult_te >= 0.5).astype(np.int64)
            neg_r = te_y == 0
            pos_r = te_y == 1
            neg_g = g_y == 0
            pos_g = g_y == 1
            ones_neg_i = np.ones(int(neg_g.sum()), dtype=np.int64)
            ones_pos_i = np.ones(int(pos_g.sum()), dtype=np.int64)

            rng_b = np.random.default_rng(202677 + DOMAINS.index(target))
            boot_raw = rng_b.multinomial(
                n_te_edgs, np.full(n_te_edgs, 1.0 / n_te_edgs), size=n_boot
            )
            bc_neg_T = np.ascontiguousarray(boot_raw[:, neg_g].T, dtype=np.int32)
            bc_pos_T = np.ascontiguousarray(boot_raw[:, pos_g].T, dtype=np.int32)
            del boot_raw
            tot_edg_n_all = bc_neg_T.sum(axis=0, dtype=np.int32)
            tot_row_n_all = (mult_te_i[neg_g] @ bc_neg_T.astype(np.int64)).astype(np.int32)
            tot_edg_p_all = bc_pos_T.sum(axis=0, dtype=np.float64)
            tot_row_p_all = (mult_te_i[pos_g] @ bc_pos_T.astype(np.int64)).astype(np.float64)
            max_k_edg = int(tot_edg_n_all.max() // 20 * 1.25) + 128
            b_idx_all = np.arange(n_boot)

            def _eval_boot_tprs(p_ix_arr: np.ndarray, bc_p_ord_i: np.ndarray, mp_ord_i32: np.ndarray | None, tot_n_v: np.ndarray, tot_p_v: np.ndarray) -> np.ndarray:
                valid_bp = (tot_n_v > 0) & (tot_p_v > 0)
                denom_p = np.where(tot_p_v > 0, tot_p_v, 1.0)
                n_p_tot = len(bc_p_ord_i)
                p_lo = int(p_ix_arr.min())
                p_hi = int(p_ix_arr.max())
                if p_hi < n_p_tot:
                    if mp_ord_i32 is None:
                        tail = bc_p_ord_i[p_hi:].sum(axis=0, dtype=np.int32)
                    else:
                        tail = (mp_ord_i32[p_hi:].astype(np.int64) @ bc_p_ord_i[p_hi:].astype(np.int64)).astype(np.int32)
                else:
                    tail = np.zeros(n_boot, dtype=np.int32)
                if p_hi > p_lo:
                    win = bc_p_ord_i[p_lo:p_hi]
                    if mp_ord_i32 is not None:
                        win = win * mp_ord_i32[p_lo:p_hi, None]
                    win_suf = np.vstack([np.cumsum(win[::-1], axis=0, dtype=np.int32)[::-1], np.zeros((1, n_boot), dtype=np.int32)]) + tail
                else:
                    win_suf = tail[None, :]
                num = win_suf[p_ix_arr - p_lo, b_idx_all].astype(np.float64)
                return np.where(valid_bp, num / denom_p, 0.0)

            for r_i in range(len(n_lab)):
                mode = "full_ft" if is_ft[r_i] else "target_only"
                coord = (target, int(n_lab[r_i]), mode, int(c_seeds[r_i]), int(s_seeds[r_i]))
                te_prob = te_prb_all[r_i].astype(np.float64)
                te_mar = te_log_all[r_i, :, 1].astype(np.float64) - te_log_all[r_i, :, 0].astype(np.float64)
                g_prob = np.bincount(te_inv, weights=te_prob, minlength=n_te_edgs) / mult_te
                g_mar = np.bincount(te_inv, weights=te_mar, minlength=n_te_edgs) / mult_te

                # 1. Exact row and EDG-weighted AUROC
                r_auc = float(roc_auc_score(te_y, te_prob))
                g_auc = float(roc_auc_score(te_y, te_prob, sample_weight=row_w))
                prow = pol.loc[coord]
                auc_err = max(auc_err, abs(r_auc - float(prow.published_row_auc)), abs(g_auc - float(prow.published_group_auc)))

                # 2. Empirical low-FPR ROC oracle TPRs + 5,000-resample EDG-block bootstrap CIs
                r_tprs, _ = weighted_tpr_at_fpr(g_mar[neg_g], mult_te_i[neg_g], g_mar[pos_g], mult_te_i[pos_g])
                e_tprs, _ = weighted_tpr_at_fpr(g_mar[neg_g], ones_neg_i, g_mar[pos_g], ones_pos_i)
                lrow = lowfpr.loc[coord]
                roc_err = max(
                    roc_err,
                    abs(r_tprs[0] - float(lrow.row_tpr_fpr001)),
                    abs(r_tprs[1] - float(lrow.row_tpr_fpr01)),
                    abs(r_tprs[2] - float(lrow.row_tpr_fpr05)),
                    abs(e_tprs[0] - float(lrow.edg_tpr_fpr001)),
                    abs(e_tprs[1] - float(lrow.edg_tpr_fpr01)),
                    abs(e_tprs[2] - float(lrow.edg_tpr_fpr05)),
                )

                sn_g, sp_g = g_mar[neg_g], g_mar[pos_g]
                mn_g_i, mp_g_i = mult_te_i[neg_g], mult_te_i[pos_g]
                ord_n = np.argsort(-sn_g, kind="mergesort")
                ord_p = np.argsort(sp_g, kind="mergesort")
                sn_d, mn_d_i = sn_g[ord_n], mn_g_i[ord_n]
                sp_a, mp_a_i = sp_g[ord_p], mp_g_i[ord_p]
                grp_starts = np.flatnonzero(np.r_[True, sn_d[1:] != sn_d[:-1]])
                grp_ends = np.r_[grp_starts[1:] - 1, len(sn_d) - 1]
                has_ties = len(grp_starts) != len(sn_d)
                p_idx_ext = np.r_[np.searchsorted(sp_a, sn_d[grp_starts], side="right"), 0]
                b_row = np.empty((n_boot, 3), dtype=np.float64)
                b_edg = np.empty((n_boot, 3), dtype=np.float64)
                n_grp = len(grp_starts)
                use_pref = n_grp > max_k_edg + 64
                pref_row_cut = int(grp_ends[max_k_edg - 1] + 1) if use_pref else len(ord_n)
                bc_p_ord = bc_pos_T[ord_p]
                mn_d_i32 = mn_d_i.astype(np.int32)
                mp_a_i32 = mp_a_i.astype(np.int32)
                for out_a, mp_use, tot_n_v, tot_p_v in (
                    (b_edg, None, tot_edg_n_all, tot_edg_p_all),
                    (b_row, mp_a_i32, tot_row_n_all, tot_row_p_all),
                ):
                    bud_001 = tot_n_v // 1000
                    bud_01 = tot_n_v // 100
                    bud_05 = tot_n_v // 20
                    if use_pref:
                        wn_sub_T = bc_neg_T[ord_n[:pref_row_cut]]
                        if mp_use is not None:
                            wn_sub_T = wn_sub_T * mn_d_i32[:pref_row_cut, None]
                        cum_raw = np.cumsum(wn_sub_T, axis=0, dtype=np.int32)
                        cum_T = cum_raw[grp_ends[:max_k_edg]] if has_ties else cum_raw
                        if not bool((cum_T[-1] > bud_05).all()):
                            wn_T = bc_neg_T[ord_n] * (mn_d_i32[:, None] if mp_use is not None else 1)
                            cum_all = np.cumsum(wn_T, axis=0, dtype=np.int32)
                            cum_T = cum_all[grp_ends] if has_ties else cum_all
                    else:
                        wn_T = bc_neg_T[ord_n] * (mn_d_i32[:, None] if mp_use is not None else 1)
                        cum_all = np.cumsum(wn_T, axis=0, dtype=np.int32)
                        cum_T = cum_all[grp_ends] if has_ties else cum_all
                    for a_i, bud_v in enumerate((bud_001, bud_01, bud_05)):
                        k_idx = (cum_T <= bud_v).sum(axis=0)
                        out_a[:, a_i] = _eval_boot_tprs(p_idx_ext[k_idx], bc_p_ord, mp_use, tot_n_v, tot_p_v)
                r_lo, r_hi = np.percentile(b_row, [2.5, 97.5], axis=0)
                g_lo, g_hi = np.percentile(b_edg, [2.5, 97.5], axis=0)
                boot_err = max(
                    boot_err,
                    abs(float(r_lo[0]) - float(lrow.row_tpr_fpr001_ci_lo)),
                    abs(float(r_hi[0]) - float(lrow.row_tpr_fpr001_ci_hi)),
                    abs(float(r_lo[1]) - float(lrow.row_tpr_fpr01_ci_lo)),
                    abs(float(r_hi[1]) - float(lrow.row_tpr_fpr01_ci_hi)),
                    abs(float(r_lo[2]) - float(lrow.row_tpr_fpr05_ci_lo)),
                    abs(float(r_hi[2]) - float(lrow.row_tpr_fpr05_ci_hi)),
                    abs(float(g_lo[0]) - float(lrow.edg_tpr_fpr001_ci_lo)),
                    abs(float(g_hi[0]) - float(lrow.edg_tpr_fpr001_ci_hi)),
                    abs(float(g_lo[1]) - float(lrow.edg_tpr_fpr01_ci_lo)),
                    abs(float(g_hi[1]) - float(lrow.edg_tpr_fpr01_ci_hi)),
                    abs(float(g_lo[2]) - float(lrow.edg_tpr_fpr05_ci_lo)),
                    abs(float(g_hi[2]) - float(lrow.edg_tpr_fpr05_ci_hi)),
                )

                # 3. Source-validation & fold-wise held-out source thresholds
                sv_prob = sv_prb_all[r_i].astype(np.float64)
                sv_mar = sv_log_all[r_i, :, 1].astype(np.float64) - sv_log_all[r_i, :, 0].astype(np.float64)
                sh_prob = sh_prb_all[r_i].astype(np.float64)
                sh_mar = sh_log_all[r_i, :, 1].astype(np.float64) - sh_log_all[r_i, :, 0].astype(np.float64)
                tau_sv_p = _select_cutoff_order_stat(sv_prob, 0.01, counts=sv_mult)
                tau_sv_m = _select_cutoff_order_stat(sv_mar, 0.01, counts=sv_mult)
                tau_drop_p = _select_cutoff_order_stat(sv_prob[~sv_ton], 0.01, counts=sv_mult[~sv_ton])
                tau_sh_p = _select_cutoff_order_stat(sh_prob, 0.01, counts=sh_mult)
                tau_sh_m = _select_cutoff_order_stat(sh_mar, 0.01, counts=sh_mult)
                tau_sh_eq_p = _select_cutoff_order_stat(sh_prob, 0.01)
                trow = tonedg.loc[coord]
                src_err = max(
                    src_err,
                    abs(float((te_prob[neg_r] >= float(prow.source_cutoff)).mean()) - float(prow.source_fpr)),
                    abs(float((te_prob[pos_r] >= float(prow.source_cutoff)).mean()) - float(prow.source_tpr)),
                    abs(float((te_prob[neg_r] >= tau_sv_p).mean()) - float(trow.cpu_pooled_prob_row_fpr)),
                    abs(float((te_mar[neg_r] >= tau_sv_m).mean()) - float(trow.pooled_logit_row_fpr)),
                    abs(float((te_prob[neg_r] >= tau_drop_p).mean()) - float(trow.drop_ton_prob_row_fpr)),
                    abs(float((te_prob[neg_r] >= tau_sh_p).mean()) - float(trow.holdout_src_prob_row_fpr)),
                    abs(float((te_prob[pos_r] >= tau_sh_p).mean()) - float(trow.holdout_src_prob_row_tpr)),
                    abs(float((te_mar[neg_r] >= tau_sh_m).mean()) - float(trow.holdout_src_logit_row_fpr)),
                    abs(float((te_prob[neg_r] >= tau_sh_eq_p).mean()) - float(trow.holdout_eq_edg_prob_row_fpr)),
                )

                # 4. Disjoint target benign calibration (+100 / +500 EDGs on both softmax and logit differences)
                tc_prob_500 = tc_prb_all[r_i].astype(np.float64)
                tc_mar_500 = tc_log_all[r_i, :, 1].astype(np.float64) - tc_log_all[r_i, :, 0].astype(np.float64)
                tc_y_500 = tc_y_all[r_i]
                for nc in (100, 500):
                    ben_p = tc_prob_500[:nc][tc_y_500[:nc] == 0]
                    ben_m = tc_mar_500[:nc][tc_y_500[:nc] == 0]
                    tau_tc_p_cpu = _select_cutoff_order_stat(ben_p, 0.01)
                    tau_tc_m = _select_cutoff_order_stat(ben_m, 0.01)
                    cprow = calprob.loc[(*coord, nc)]
                    crow = callog.loc[(*coord, nc)]
                    cpu_p_fpr = float((te_prob[neg_r] >= tau_tc_p_cpu).mean())
                    cpu_p_tpr = float((te_prob[pos_r] >= tau_tc_p_cpu).mean())
                    cpu_prob_cal_passes += int(cpu_p_fpr <= 0.05 and cpu_p_tpr >= 0.20)
                    cal_err = max(
                        cal_err,
                        abs(float((te_prob[neg_r] >= float(cprow.threshold)).mean()) - float(cprow.fpr_row)),
                        abs(float((te_prob[pos_r] >= float(cprow.threshold)).mean()) - float(cprow.tpr_row)),
                        abs(float((te_mar[neg_r] >= tau_tc_m).mean()) - float(crow.logit_fpr)),
                        abs(float((te_mar[pos_r] >= tau_tc_m).mean()) - float(crow.logit_tpr)),
                    )
            print(f"  Verified RQ4 bundle {target} (120/120 runs)", flush=True)

    check(
        f"RQ4 Audit Bundle: standalone score-level recomputation matches all 480 AUROCs, 2,880 ROC-oracle points, {n_boot}-resample bootstrap CIs, source cutoffs, and 1,920 target calibrations",
        max(auc_err, roc_err, boot_err, src_err, cal_err) <= 1e-10 and cpu_prob_cal_passes == 436,
        dict(max_auc_err=auc_err, max_roc_err=roc_err, max_boot_err=boot_err, max_src_err=src_err, max_cal_err=cal_err, cpu_prob_cal_passes=cpu_prob_cal_passes),
    )


def verify_sensitivity_and_code():
    sampling = pd.concat([pd.read_csv(SENS / f"sampling_{t}.csv") for t in DOMAINS], ignore_index=True)
    cal = pd.concat([pd.read_csv(SENS / f"calibration_{t}.csv") for t in DOMAINS], ignore_index=True)
    calw = pd.read_csv(SENS / "calibration_saturation_weighting.csv").rename(columns={"checkpoint_seed": "model_seed"})
    callog = pd.read_csv(SENS / "rq4_calibration_logit.csv").rename(columns={"checkpoint_seed": "model_seed"})
    neural = pd.read_csv(SENS / "passive_neural_coordinates.csv")
    ckey = ["target", "n_labeled", "mode", "model_seed", "support_seed", "n_calibration"]
    check(
        "Sensitivity: passive sampling (720), target benign calibration (960), and passive neural (120) grids disjoint and complete",
        grid(sampling, ["target", "sampling", "n_labeled", "support_seed", "stage"], [DOMAINS, ("balanced", "uniform_group", "row_arrival"), (20, 50, 100), SUPPORT_SEEDS, ("S0", "S1", "S2", "S3")])
        and sampling.support_test_group_overlap.eq(0).all()
        and grid(cal, ckey, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS, (100, 500)])
        and cal.calibration_support_group_overlap.eq(0).all()
        and cal.calibration_test_group_overlap.eq(0).all()
        and grid(calw, ckey, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS, (100, 500)])
        and grid(callog, ckey, [DOMAINS, (50, 100, 500, 1000), ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS, (100, 500)])
        and grid(neural, ["target", "mode", "checkpoint_seed", "support_seed"], [DOMAINS, ("full_ft", "target_only"), (2026, 2027, 2028), SUPPORT_SEEDS])
        and neural.support_group_overlap.eq(0).all(),
    )

    y_ex = np.array([1] + [0] * 100, dtype=np.int64)
    s_gap = np.array([0.798, 0.800, 0.793] + [0.100] * 98, dtype=np.float64)
    s_tie = np.array([0.793, 0.800, 0.793] + [0.100] * 98, dtype=np.float64)
    w_tpr, _ = weighted_tpr_at_fpr(s_gap[1:], np.ones(100), s_gap[:1], np.ones(1), alphas=(0.01,))
    cutoff = select_weighted_fpr_cutoff(s_gap[1:], np.ones(100), 0.01)
    check(
        "ROC utilities: empirical low-FPR supremum and tie-safe threshold selection verified",
        close(oracle_test_tpr_at_fpr(y_ex, s_gap, 0.01), 1.0)
        and close(oracle_test_tpr_at_fpr(y_ex, s_tie, 0.01), 0.0)
        and close(w_tpr[0], 1.0)
        and cutoff == 0.8,
    )

    collect_txt = (ROOT / "CODE/analysis/collect_reruns.py").read_text(encoding="utf-8")
    fig_txt = (ROOT / "CODE/figures/plot_empirical_figures.py").read_text(encoding="utf-8")
    req_plot_inputs = (
        "lodo_main_matrix.csv",
        "metrics_long.json",
        "metrics.json",
        "qtransport_cdf_controls.csv",
        "staircase_metrics.csv",
        "coordinate_rows.csv",
    )
    failures = []
    for p in (ROOT / "CODE").rglob("*.py"):
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            failures.append(f"{p.relative_to(ROOT)}:{e.lineno}: {e.msg}")
    from CODE.run_paper import COMMANDS
    check(
        "Repository: Python syntax, CLI entry points, and figure input paths verified",
        not failures
        and all((ROOT / p).is_file() for p, _ in COMMANDS.values())
        and all(inp in collect_txt and inp in fig_txt for inp in req_plot_inputs),
        failures,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "RESULTS/reruns/verification/verify_report.json")
    p.add_argument(
        "--rq4-bundle",
        type=Path,
        default=None,
        help="Optional path to rq4_n50_audit_bundle.npz (GitHub Release asset) for standalone score-level RQ4 recomputation.",
    )
    args = p.parse_args()
    for fn in (verify_archived_records, verify_rq1, verify_rq2, verify_rq3, verify_rq4, verify_sensitivity_and_code):
        try:
            fn()
        except Exception as e:
            check(fn.__name__, False, f"{type(e).__name__}: {e}")
    if args.rq4_bundle is not None:
        try:
            verify_rq4_bundle(args.rq4_bundle)
        except Exception as e:
            check("verify_rq4_bundle", False, f"{type(e).__name__}: {e}")
    passed = all(c["passed"] for c in CHECKS)
    result = dict(passed=passed, n_passed=sum(c["passed"] for c in CHECKS), n_total=len(CHECKS), checks=CHECKS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{result['n_passed']}/{result['n_total']} verification checks passed. Report: {args.output}")
    for c in CHECKS:
        if not c["passed"]:
            print("FAIL:", c["name"], c["details"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
