"""Process the E4 (BERTimbau) files downloaded from Colab.

Reads the three CSVs from notebooks/ (or the project root), saves them to
results/predictions/ and prints metrics + McNemar against the linear SVM
(run `python -m fakebr run e1 e2` first for the SVM comparison).

Usage:  python scripts/process_e4.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from fakebr.data import load_corpus
from fakebr.evaluation import mcnemar, metrics

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions"

TAGS = {
    "bertimbau_full":                 "bertimbau_full.csv",
    "bertimbau_normalized":           "bertimbau_normalized.csv",
    "bertimbau_train_full_test_norm": "bertimbau_train_full_test_norm.csv",
}


def find_csv(name: str) -> Path:
    """The files may have been saved in notebooks/ or in the project root."""
    for d in [ROOT / "notebooks", ROOT]:
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found. Put it in notebooks/ or in the project root.")


def main() -> None:
    # reference labels (pair order)
    ref = load_corpus("full")[["pair_id", "label"]].sort_values(["pair_id", "label"]).reset_index(drop=True)
    y = ref["label"].to_numpy()
    PRED.mkdir(parents=True, exist_ok=True)

    results = {}
    for tag, fname in TAGS.items():
        df = pd.read_csv(find_csv(fname)).sort_values(["pair_id", "label"]).reset_index(drop=True)
        assert (df["pair_id"].to_numpy() == ref["pair_id"].to_numpy()).all(), f"{fname}: pair_id mismatch"
        assert (df["label"].to_numpy() == ref["label"].to_numpy()).all(), f"{fname}: label mismatch"
        df.to_csv(PRED / f"{tag}.csv", index=False, float_format="%.6f")
        results[tag] = df["pred"].to_numpy()
        print(f"{tag}: {metrics(y, df['pred'].to_numpy(), df['score'].to_numpy())}")

    pf_path = ROOT / "notebooks" / "e4_bertimbau_per_fold.csv"
    if not pf_path.exists():
        pf_path = ROOT / "e4_bertimbau_per_fold.csv"
    if pf_path.exists():
        pf = pd.read_csv(pf_path)
        print("\n--- per fold ---")
        print(pf.groupby("tag")[["accuracy", "f1_macro", "roc_auc"]].agg(["mean", "std"]).round(4).to_string())
        pf.to_csv(ROOT / "results" / "e4_bertimbau_per_fold.csv", index=False, float_format="%.4f")
    else:
        print("e4_bertimbau_per_fold.csv not found")

    for version in ("full", "normalized"):
        svm_path = PRED / f"{version}_LinearSVM.csv"
        if svm_path.exists():
            svm = pd.read_csv(svm_path).sort_values(["pair_id", "label"]).reset_index(drop=True)
            print(f"\n--- McNemar: bertimbau_{version} vs LinearSVM_{version} ---")
            print(mcnemar(y, results[f"bertimbau_{version}"], svm["pred"].to_numpy()))


if __name__ == "__main__":
    main()
