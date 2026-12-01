"""Features that do not depend on the vocabulary (used in experiment E3).

There are two groups:

* `surface_features`: computed directly from the text, so they apply both to
  the full texts and to the size-normalized texts.
* `LINGUISTIC_META_FEATURES`: the linguistic features that the corpus already
  provides in the *-meta.txt files. They were computed on the full texts, so
  they only make sense in the experiment with `full_texts`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .data import META_NUMERIC_COLUMNS

# `n_links` is left out: the value "None" only appears in true news (1,393 of
# 3,600) and never in fake news. It is a collection artifact, not a linguistic
# property, and would hand part of the label to the classifier.
LEAKY_META_FEATURES = ["n_links"]
LINGUISTIC_META_FEATURES = [c for c in META_NUMERIC_COLUMNS if c not in LEAKY_META_FEATURES]

_WORD = re.compile(r"\w+", re.UNICODE)
_SENT = re.compile(r"[.!?]+")


def _surface(text: str) -> dict:
    words = _WORD.findall(text)
    n_words = len(words)
    n_chars = len(text)
    safe_w = max(n_words, 1)
    safe_c = max(n_chars, 1)
    n_sent = max(len([s for s in _SENT.split(text) if s.strip()]), 1)
    return {
        "n_words": n_words,
        "n_chars": n_chars,
        "n_sentences": n_sent,
        "avg_word_len": sum(map(len, words)) / safe_w,
        "avg_sentence_len": n_words / n_sent,
        "type_token_ratio": len({w.lower() for w in words}) / safe_w,
        "uppercase_word_ratio": sum(w.isupper() and len(w) > 1 for w in words) / safe_w,
        "digit_ratio": sum(ch.isdigit() for ch in text) / safe_c,
        "exclamation_ratio": text.count("!") / safe_c,
        "question_ratio": text.count("?") / safe_c,
        "quote_ratio": sum(text.count(q) for q in ('"', "“", "”")) / safe_c,
        "newline_ratio": text.count("\n") / safe_c,
    }


def surface_features(texts: pd.Series) -> pd.DataFrame:
    """Surface features (length, punctuation, uppercase, etc.)."""
    return pd.DataFrame([_surface(t) for t in texts], index=texts.index)


def length_feature(texts: pd.Series) -> pd.DataFrame:
    """Only the number of words: the 'classifier that does not read the text'."""
    return pd.DataFrame({"n_words": [len(_WORD.findall(t)) for t in texts]}, index=texts.index)


def links_missing_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """Indicator of the n_links == None artifact (to demonstrate the leak)."""
    return pd.DataFrame({"n_links_is_none": df["n_links"].isna().astype(np.int8)}, index=df.index)
