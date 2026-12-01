"""Classifiers used in the experiments.

Hyperparameters are fixed (common values from the literature), so that the
comparison between corpus versions is not affected by tuning. This is a
limitation.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .evaluation import SEED


def tfidf(max_features: int | None = None) -> TfidfVectorizer:
    """Word unigrams + bigrams, sublinear TF, no stopword list."""
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        max_features=max_features,
        token_pattern=r"(?u)\b\w+\b",
    )


def naive_bayes() -> Pipeline:
    return Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.1))])


def linear_svm() -> Pipeline:
    return Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=1.0, random_state=SEED))])


def random_forest_text() -> Pipeline:
    # Caps the vocabulary: RF on ~10^5 sparse dimensions is slow and gains nothing.
    return Pipeline(
        [
            ("tfidf", tfidf(max_features=20_000)),
            ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
        ]
    )


TEXT_MODELS = {
    "NaiveBayes": naive_bayes,
    "LinearSVM": linear_svm,
    "RandomForest": random_forest_text,
}


def logreg_features() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )


def random_forest_features() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)),
        ]
    )


FEATURE_MODELS = {
    "LogReg": logreg_features,
    "RandomForest": random_forest_features,
}
