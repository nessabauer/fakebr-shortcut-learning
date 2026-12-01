"""Build the inputs of the E11 notebook (BERTimbau on the bias tests).

The cleaned texts and the splits are computed here, with the same code as
E7, E8 and E9, so that Colab uses exactly the same data. Outputs:

    notebooks/e11_inputs.csv.gz    pair_id, label, fold, source, text_norm,
                                   text_no_markers, text_content_only
    notebooks/e11_e9_splits.json   training and test pairs of every E9 run

Usage:  python scripts/make_e11_inputs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fakebr.ablation import ALL_MARKER_GROUPS, _function_words, clean, content_only
from fakebr.data import load_corpus
from fakebr.evaluation import assign_folds
from fakebr.robust import N_SEEDS, SOURCES, _true_source, train_pairs_per_condition

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def main() -> None:
    df = load_corpus("normalized")
    df["fold"] = assign_folds(df["pair_id"])
    df["source"] = _true_source(df)
    func = _function_words(df["text"])
    df["text_no_markers"] = df["text"].map(lambda t: clean(t, ALL_MARKER_GROUPS, True))
    df["text_content_only"] = content_only(df["text"], func)
    cols = ["pair_id", "label", "fold", "source", "text", "text_no_markers", "text_content_only"]
    out = df[cols].rename(columns={"text": "text_norm"})
    out.to_csv(OUT / "e11_inputs.csv.gz", index=False, compression="gzip")

    # Same splits as E9 (robust.e9): 962 training pairs in every condition.
    n_train = train_pairs_per_condition(df)
    splits = {"n_train_pairs": n_train, "runs": []}
    for target in SOURCES:
        origin = next(s for s in SOURCES if s != target)
        tgt = df[df["source"] == target].reset_index(drop=True)
        org = df[df["source"] == origin]
        folds = assign_folds(tgt["pair_id"])
        test_pairs = sorted(int(p) for p in tgt["pair_id"].unique())
        for k in range(5):
            tr_pairs = tgt.loc[folds != k, "pair_id"].unique()
            chosen = np.random.default_rng(k).choice(tr_pairs, n_train, replace=False)
            splits["runs"].append({
                "train": target, "test": target, "kind": "same_outlet", "rep": k,
                "train_pairs": sorted(int(p) for p in chosen),
                "test_pairs": sorted(int(p) for p in tgt.loc[folds == k, "pair_id"].unique()),
            })
        org_pairs = org["pair_id"].unique()
        for seed in range(N_SEEDS):
            chosen = np.random.default_rng(seed).choice(org_pairs, n_train, replace=False)
            splits["runs"].append({
                "train": origin, "test": target, "kind": "other_outlet", "rep": seed,
                "train_pairs": sorted(int(p) for p in chosen), "test_pairs": test_pairs,
            })
    (OUT / "e11_e9_splits.json").write_text(json.dumps(splits), encoding="utf-8")

    size = (OUT / "e11_inputs.csv.gz").stat().st_size / 1e6
    print(f"e11_inputs.csv.gz: {len(out)} rows, {size:.1f} MB")
    print(f"e11_e9_splits.json: {len(splits['runs'])} runs, {n_train} training pairs each")
    print(out[["source"]].value_counts().to_string())


if __name__ == "__main__":
    main()
