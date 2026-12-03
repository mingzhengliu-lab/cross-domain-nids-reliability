"""Resolve relative result locations inside the distributed paper project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAPPINGS = (
    ("RESULTS/stage3/", "RESULTS/stage3_lodo/stage3/"),
    ("RESULTS/adaptation/", "RESULTS/low_label/adaptation/"),
    ("RESULTS/low_budget/", "RESULTS/low_label/target_label_budget_confirmation/"),
    ("RESULTS/tabular_baselines/", "RESULTS/model_family/tabular_baselines/"),
    ("RESULTS/anomaly/", "RESULTS/model_family/anomaly/"),
)

def resolve_artifact(value, root=PROJECT_ROOT):
    text = str(value).replace("\\", "/")
    for old, new in MAPPINGS:
        if text.startswith(old):
            return Path(root) / new / text[len(old):]
    path = Path(text)
    return path if path.is_absolute() else Path(root) / path
