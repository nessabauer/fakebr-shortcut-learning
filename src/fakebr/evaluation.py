"""Pair-grouped cross-validation, metrics and McNemar's test.

Why group by pair: fake news N and true news N cover the same subject. If one
lands in training and the other in test, the model sees the subject with the
opposite label. Keeping both texts in the same fold makes every fold balanced
(50% fake) and no subject appears in training and test at the same time.

Folds are assigned here (rather than with GroupKFold) so that the BERTimbau
notebook on Colab reproduces exactly the same folds regardless of the
scikit-learn version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

N_FOLDS = 5
SEED = 42


def assign_folds(pair_ids, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Return the fold (0..n_folds-1) of each row, the same for both texts of a pair."""
    pair_ids = np.asarray(pair_ids)
    uniq = np.sort(np.unique(pair_ids))
    perm = np.random.default_rng(seed).permutation(uniq)
    fold_of = {int(pid): i % n_folds for i, pid in enumerate(perm)}
    return np.array([fold_of[int(p)] for p in pair_ids])


def _take(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _scores(model: BaseEstimator, X) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def metrics(y_true, y_pred, y_score=None) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_fake": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
    return out


@dataclass
class CVResult:
    per_fold: pd.DataFrame
    oof_pred: np.ndarray
    oof_score: np.ndarray
    # Predictions of the same model on an alternative version of the test set
    # (e.g. train on full texts, test on normalized texts).
    alt_per_fold: pd.DataFrame | None = None
    alt_oof_pred: np.ndarray | None = None
    alt_oof_score: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def cross_validate(
    make_model: Callable[[], BaseEstimator],
    X,
    y,
    folds: np.ndarray,
    X_alt_test=None,
) -> CVResult:
    """Cross-validation with predefined folds.

    `X_alt_test`, if given, must hold the same rows as `X` in another version
    (same order). The model trained on `X` is also evaluated on it.
    """
    y = np.asarray(y)
    oof_pred = np.empty_like(y)
    oof_score = np.empty(len(y), dtype=float)
    alt_pred = np.empty_like(y) if X_alt_test is not None else None
    alt_score = np.empty(len(y), dtype=float) if X_alt_test is not None else None
    rows, alt_rows = [], []

    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        model = make_model()
        model.fit(_take(X, tr), y[tr])

        oof_pred[te] = model.predict(_take(X, te))
        oof_score[te] = _scores(model, _take(X, te))
        rows.append({"fold": int(k), **metrics(y[te], oof_pred[te], oof_score[te])})

        if X_alt_test is not None:
            Xa = _take(X_alt_test, te)
            alt_pred[te] = model.predict(Xa)
            alt_score[te] = _scores(model, Xa)
            alt_rows.append({"fold": int(k), **metrics(y[te], alt_pred[te], alt_score[te])})

    return CVResult(
        per_fold=pd.DataFrame(rows),
        oof_pred=oof_pred,
        oof_score=oof_score,
        alt_per_fold=pd.DataFrame(alt_rows) if alt_rows else None,
        alt_oof_pred=alt_pred,
        alt_oof_score=alt_score,
    )


def summarize(per_fold: pd.DataFrame) -> dict:
    """Mean and standard deviation across folds, ready for a table."""
    cols = [c for c in per_fold.columns if c != "fold"]
    out = {}
    for c in cols:
        out[f"{c}_mean"] = per_fold[c].mean()
        out[f"{c}_std"] = per_fold[c].std(ddof=1)
    return out


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact (binomial) McNemar test between two classifiers.

    b = A right and B wrong; c = A wrong and B right. Under H0 (same error
    rate), b ~ Binomial(b + c, 0.5).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": p}


def pairwise_mcnemar(y_true, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for a, b in combinations(preds, 2):
        rows.append({"model_a": a, "model_b": b, **mcnemar(y_true, preds[a], preds[b])})
    return pd.DataFrame(rows)
