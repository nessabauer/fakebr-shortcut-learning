"""E9 (swapping the source of the true news) and E10 (Dietterich's 5x2cv test).

E9 - Question: did the SVM on the normalized texts learn the style of a
specific outlet of true news? True news come mostly from G1 (2,298 pairs) and
Estadão (1,203 pairs); fake news come almost all from the same site in both
groups, and the category mix is similar. We train on the pairs of one outlet
and test on the pairs of the other. So that the comparison does not depend on
training size, every condition trains on the same number of pairs (80% of the
pairs of the smaller outlet): within an outlet, 5 pair-grouped folds with the
training set subsampled; across outlets, 5 draws from the origin outlet.

Limitation: only the source of the true news changes. The source of the fake
news cannot be varied, because 93% of them come from a single site.

E10 - Dietterich's (1998) paired 5x2cv test: 5 repetitions of 2-fold
cross-validation (grouped by pair). For repetition i and fold j, p_i^(j) is
the difference between the error rates of the two procedures; with
s_i^2 = (p_i^(1) - mean_i)^2 + (p_i^(2) - mean_i)^2, the statistic is
t = p_1^(1) / sqrt(sum(s_i^2) / 5), Student-t distributed with 5 degrees of
freedom under the null hypothesis.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .ablation import ALL_MARKER_GROUPS, RESULTS, _function_words, clean, content_only
from .data import load_corpus
from .evaluation import assign_folds, metrics
from .models import linear_svm, naive_bayes

SOURCES = {"G1": "g1.globo", "Estadão": "estadao"}
N_SEEDS = 5
MODELS = {"LinearSVM": linear_svm, "NaiveBayes": naive_bayes}


def _true_source(df: pd.DataFrame) -> pd.Series:
    """Outlet of the true news of each pair (G1, Estadão or other)."""
    true = df[df["label"] == 0].set_index("pair_id")["domain"]
    def to_src(d: str) -> str:
        for name, key in SOURCES.items():
            if key in d:
                return name
        return "other"
    return df["pair_id"].map(true.map(to_src))


def train_pairs_per_condition(df: pd.DataFrame) -> int:
    """Same training size in every condition: 80% of the pairs of the smaller outlet."""
    return int(round(0.8 * min((df[df.label == 0]["source"] == s).sum() for s in SOURCES)))


def e9() -> pd.DataFrame:
    print("\n=== E9: swapping the source of the true news (normalized texts) ===")
    df = load_corpus("normalized")
    df["source"] = _true_source(df)
    print(df[df.label == 0]["source"].value_counts().to_string())

    n_train_pairs = train_pairs_per_condition(df)
    print(f"  training pairs in every condition: {n_train_pairs}")

    rows = []
    for target in SOURCES:
        origin = next(s for s in SOURCES if s != target)
        tgt = df[df["source"] == target].reset_index(drop=True)
        org = df[df["source"] == origin].reset_index(drop=True)
        y_t = tgt["label"].to_numpy()
        folds = assign_folds(tgt["pair_id"])
        for mname, make in MODELS.items():
            # Same outlet: 5 pair-grouped folds on the target; the training set of
            # each fold is subsampled to n_train_pairs pairs.
            in_accs = []
            for k in range(5):
                tr_pairs = tgt.loc[folds != k, "pair_id"].unique()
                chosen = np.random.default_rng(k).choice(tr_pairs, n_train_pairs, replace=False)
                tr = tgt[tgt["pair_id"].isin(chosen)]
                te = tgt[folds == k]
                pred = make().fit(tr["text"], tr["label"]).predict(te["text"])
                in_accs.append((pred == te["label"].to_numpy()).mean())
            acc_in = float(np.mean(in_accs))
            # Cross-outlet: train on n_train_pairs pairs of the other outlet, test on the whole target.
            accs, recs = [], []
            org_pairs = org["pair_id"].unique()
            for seed in range(N_SEEDS):
                chosen = np.random.default_rng(seed).choice(org_pairs, n_train_pairs, replace=False)
                tr = org[org["pair_id"].isin(chosen)]
                model = make().fit(tr["text"], tr["label"])
                m = metrics(y_t, model.predict(tgt["text"]))
                accs.append(m["accuracy"])
                recs.append(m["recall_fake"])
            rows.append({
                "train": origin, "test": target, "model": mname,
                "test_pairs": tgt["pair_id"].nunique(), "train_pairs": n_train_pairs,
                "acc_same_outlet": acc_in, "acc_same_outlet_std": np.std(in_accs, ddof=1),
                "acc_other_outlet": np.mean(accs), "acc_other_outlet_std": np.std(accs, ddof=1),
                "recall_fake_other_outlet": np.mean(recs),
                "drop": acc_in - np.mean(accs),
            })
            print(f"  [{mname}] train {origin} -> test {target}: same outlet {acc_in:.4f}, "
                  f"other outlet {np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "e9_cross_source.csv", index=False, float_format="%.4f")
    print("\n### E9\n" + out.to_string(index=False, float_format="%.4f"))
    return out


# ----------------------------------------------------------------------------- E10
def five_by_two_cv(make_a: Callable, xa: pd.Series, make_b: Callable, xb: pd.Series,
                   y: np.ndarray, pair_ids: pd.Series, seed0: int = 100) -> dict:
    """Paired 5x2cv test. xa and xb are the same articles (same order) in two versions."""
    p = np.zeros((5, 2))
    err_a, err_b = [], []
    for i in range(5):
        folds = assign_folds(pair_ids, n_folds=2, seed=seed0 + i)
        for j in (0, 1):
            tr, te = np.where(folds != j)[0], np.where(folds == j)[0]
            ea = 1 - (make_a().fit(xa.iloc[tr], y[tr]).predict(xa.iloc[te]) == y[te]).mean()
            eb = 1 - (make_b().fit(xb.iloc[tr], y[tr]).predict(xb.iloc[te]) == y[te]).mean()
            p[i, j] = ea - eb
            err_a.append(ea)
            err_b.append(eb)
    mean_i = p.mean(axis=1)
    s2 = ((p - mean_i[:, None]) ** 2).sum(axis=1)
    t = p[0, 0] / np.sqrt(s2.mean())
    pval = 2 * stats.t.sf(abs(t), df=5)
    return {"acc_a": 1 - np.mean(err_a), "acc_b": 1 - np.mean(err_b),
            "mean_error_diff_a_minus_b": p.mean(), "t": t, "p_value": pval}


def e10() -> pd.DataFrame:
    print("\n=== E10: Dietterich's 5x2cv test for the main comparisons ===")
    full, norm = load_corpus("full"), load_corpus("normalized")
    y = norm["label"].to_numpy()
    pid = norm["pair_id"]
    func = _function_words(norm["text"])
    no_markers = norm["text"].map(lambda t: clean(t, ALL_MARKER_GROUPS, True))
    only_content = content_only(norm["text"], func)

    comparisons = [
        ("E1", "SVM vs NB (full)", linear_svm, full["text"], naive_bayes, full["text"]),
        ("E2a", "SVM vs NB (normalized)", linear_svm, norm["text"], naive_bayes, norm["text"]),
        ("E7", "normalized SVM vs SVM without markers", linear_svm, norm["text"], linear_svm, no_markers),
        ("E8", "normalized SVM vs SVM content only", linear_svm, norm["text"], linear_svm, only_content),
    ]
    rows = []
    for exp, desc, ma, xa, mb, xb in comparisons:
        print(f"  [{exp}] {desc}...", flush=True)
        rows.append({"experiment": exp, "comparison": desc, **five_by_two_cv(ma, xa, mb, xb, y, pid)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "e10_5x2cv.csv", index=False, float_format="%.6g")
    print("\n### E10\n" + out.to_string(index=False, float_format="%.4g"))
    return out
