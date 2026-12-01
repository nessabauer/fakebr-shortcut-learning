"""Print the E1-E3 result tables compactly.

Usage:  python scripts/print_tables.py
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
pd.set_option("display.width", 250)

TABLES = [
    ("e1_full_summary.csv", ["version", "model"]),
    ("e2_normalized_summary.csv", ["version", "model"]),
    ("e3_features_summary.csv", ["version", "features", "model"]),
]
COLS = ["accuracy_mean", "accuracy_std", "f1_macro_mean", "recall_fake_mean", "roc_auc_mean"]

for name, keys in TABLES:
    print(f"\n{name}")
    print(pd.read_csv(R / name)[keys + COLS].round(3).to_string(index=False))
