"""Coordinate and operating-point checks shared by the RQ4 rerun analyses."""
from pathlib import Path
from itertools import product
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RERUNS = Path(__file__).resolve().parents[2] / "RESULTS/reruns"
COORDINATES = RERUNS / "deployment_summary/coordinate_rows.csv"
POLICIES = RERUNS / "threshold_sensitivity/rq4_threshold_policies.csv"
KEY = ["target", "n_labeled", "mode", "checkpoint_seed", "support_seed"]


def read_grid(path, targets, budgets, modes, model_seeds, support_seeds):
    path = Path(path)
    frame = pd.read_csv(path, float_precision="round_trip")
    frame = frame.loc[frame["n_labeled"] > 0].set_index(KEY, verify_integrity=True)
    wanted = pd.MultiIndex.from_tuples(product(targets, budgets, modes, model_seeds, support_seeds), names=KEY)
    missing = wanted.difference(frame.index)
    if len(missing):
        raise ValueError(f"{path}: missing RQ4 coordinate {missing[0]} ({len(missing)} missing)")
    return frame.loc[wanted]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_values(row, values):
    for name, expected in values.items():
        actual = row[name]
        if not np.isclose(actual, expected, rtol=1e-9, atol=1e-10):
            raise ValueError(f"RQ4 {row.name}: {name} is {actual}, but the run gives {expected}")


def check_policy(row, run_folder, labels, probabilities, margins, weights):
    if "result_sha256" in row and row["result_sha256"] != sha256(run_folder / "result.json"):
        raise ValueError(f"RQ4 {row.name}: policy and adaptation record come from different runs")
    values = {
        "published_row_auc": roc_auc_score(labels, probabilities),
        "published_group_auc": roc_auc_score(labels, probabilities, sample_weight=weights),
    }
    for prefix, scores in (("source", probabilities), ("margin", margins)):
        positive = scores >= row[f"{prefix}_cutoff"]
        values[f"{prefix}_fpr"] = positive[labels == 0].mean()
        values[f"{prefix}_tpr"] = positive[labels == 1].mean()
    require_values(row, values)


def run_with_policy(output, policy, inputs, skip_existing, operation):
    """Reuse a completed table only with the same policy and upstream artifacts."""
    digest = hashlib.sha256()
    for path in (policy, __file__, operation.__code__.co_filename):
        digest.update(sha256(path).encode())
    for root, pattern in inputs:
        root = Path(root)
        digest.update(pattern.encode())
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(path).encode())
    signature = digest.hexdigest()
    stamp = output.with_suffix(".inputs.sha256")
    if skip_existing and output.is_file() and stamp.is_file():
        if stamp.read_text().split() == [signature, sha256(output)]:
            return
    operation()
    stamp.write_text(f"{signature} {sha256(output)}\n", encoding="ascii")
