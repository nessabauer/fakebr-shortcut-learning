"""Loading the Fake.Br Corpus.

Expected layout (clone of https://github.com/roneysco/Fake.br-Corpus):

    data/Fake.br-Corpus/
        full_texts/{fake,true}/N.txt
        full_texts/{fake,true}-meta-information/N-meta.txt
        size_normalized_texts/{fake,true}/N.txt

The fake news N.txt and the true news N.txt form a pair about the same
subject. Only pairs present in every folder are used (see `common_pair_ids`).
The pair identifier (`pair_id`) keeps both texts of a pair in the same
cross-validation fold.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "data" / "Fake.br-Corpus"

VERSIONS = {"full": "full_texts", "normalized": "size_normalized_texts"}

# Order of the 25 lines of each *-meta.txt file (corpus README).
META_COLUMNS = [
    "author",
    "link",
    "category",
    "date",
    "n_tokens",
    "n_words_no_punct",
    "n_types",
    "n_links",
    "n_uppercase_words",
    "n_verbs",
    "n_subj_imp_verbs",
    "n_nouns",
    "n_adjectives",
    "n_adverbs",
    "n_modal_verbs",
    "n_sing_1_2_pronouns",
    "n_plural_1_pronouns",
    "n_pronouns",
    "pausality",
    "n_chars",
    "avg_sentence_len",
    "avg_word_len",
    "pct_spelling_errors",
    "emotiveness",
    "diversity",
]
META_TEXT_COLUMNS = META_COLUMNS[:4]
META_NUMERIC_COLUMNS = META_COLUMNS[4:]

LABELS = {"fake": 1, "true": 0}


def _read(path: Path) -> str:
    # utf-8-sig strips the BOM found at the start of some files.
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _read_meta(path: Path) -> dict:
    lines = [ln.strip() for ln in _read(path).splitlines()]
    if len(lines) != len(META_COLUMNS):
        raise ValueError(f"{path}: expected {len(META_COLUMNS)} lines, got {len(lines)}")
    return dict(zip(META_COLUMNS, lines))


def common_pair_ids(corpus_dir: Path | str = CORPUS_DIR) -> list[int]:
    """Pair IDs present in every folder (full texts, normalized texts and metadata).

    The folders do not have exactly the same IDs: `full_texts` has pairs 586
    and 1607, which are missing from `size_normalized_texts`; the latter has
    pairs 697 and 1468, which are missing from `full_texts` (and have no
    metadata). Using only the intersection (3,598 pairs, 7,196 texts) makes
    the two versions comparable text by text. `scripts/check_alignment.py`
    checks this.
    """
    corpus_dir = Path(corpus_dir)
    sets = []
    for name in LABELS:
        for folder in VERSIONS.values():
            sets.append({int(p.stem) for p in (corpus_dir / folder / name).glob("*.txt")})
        meta = corpus_dir / "full_texts" / f"{name}-meta-information"
        sets.append({int(p.stem.removesuffix("-meta")) for p in meta.glob("*-meta.txt")})
    return sorted(set.intersection(*sets))


def load_corpus(version: str = "full", corpus_dir: Path | str = CORPUS_DIR) -> pd.DataFrame:
    """Load the corpus into a DataFrame with one row per news article.

    Columns: pair_id, label (1 = fake, 0 = true), text, the 25 metadata fields
    and `domain`. Metadata always come from `full_texts`, because the corpus
    has no metadata for the normalized version.
    """
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {list(VERSIONS)}")
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"Corpus not found at {corpus_dir}. Run: python scripts/download_data.py"
        )

    rows = []
    for pair_id in common_pair_ids(corpus_dir):
        for name, label in LABELS.items():
            path = corpus_dir / VERSIONS[version] / name / f"{pair_id}.txt"
            meta_dir = corpus_dir / "full_texts" / f"{name}-meta-information"
            row = {"pair_id": pair_id, "label": label, "text": _read(path)}
            row.update(_read_meta(meta_dir / f"{pair_id}-meta.txt"))
            rows.append(row)

    df = pd.DataFrame(rows)
    for col in META_NUMERIC_COLUMNS:
        # "None" appears in n_links for ~1/3 of the true news and never in the fake ones.
        df[col] = pd.to_numeric(df[col].replace({"None": np.nan, "": np.nan}), errors="coerce")
    df["domain"] = df["link"].map(lambda u: urlparse(u).netloc.removeprefix("www."))
    df = df.sort_values(["pair_id", "label"]).reset_index(drop=True)

    _check_pairs(df)
    return df


def _check_pairs(df: pd.DataFrame) -> None:
    counts = df.groupby("pair_id")["label"].agg(["count", "sum"])
    bad = counts[(counts["count"] != 2) | (counts["sum"] != 1)]
    if not bad.empty:
        raise ValueError(f"Incomplete pairs in the corpus: {bad.index.tolist()[:10]}...")
