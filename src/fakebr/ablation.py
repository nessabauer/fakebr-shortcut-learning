"""E7: removal of the sources' style markers (ablation).

Hypothesis: part of the performance on the normalized texts comes from the
sources' writing markers (dating by weekday, outlet names, calls to action
such as "leia também", author signature in parentheses), not from veracity.

Procedure: remove each group of markers from the normalized texts, retrain
with the same folds and measure the change in accuracy.

Control: a drop could come just from removing vocabulary. For each group, the
same number of randomly drawn words with similar document frequency (same
log2 document-frequency bucket) is also removed, and the drops are compared.

Limitation: the marker lists were defined after looking at the top-weighted
terms of E5, so they are not independent of the data. The control reduces,
but does not eliminate, this problem.

The patterns below are in Portuguese because they match the corpus text.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT, load_corpus
from .evaluation import assign_folds, cross_validate, mcnemar, summarize
from .models import linear_svm, naive_bayes

RESULTS = PROJECT_ROOT / "results"
FLAGS = re.IGNORECASE

# Word/expression patterns. URLs are kept apart because they are not part of the control.
GROUPS: dict[str, list[str]] = {
    "temporal": [  # weekdays, months and words such as "today", "this"
        r"\b(?:segunda|terça|terca|quarta|quinta|sexta)(?:-feira)?\b",
        r"\b(?:sábado|sabado|domingo)\b",
        r"\bfeira\b",
        r"\b(?:hoje|ontem|amanhã|amanha|nesta|neste)\b",
        r"\b(?:janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|"
        r"setembro|outubro|novembro|dezembro)\b",
    ],
    "outlet": [  # names of news outlets and sites
        r"\b(?:g1|globo|estadão|estadao|folha|uol|reuters|bbc)\b",
        r"\bdi[áa]rio do brasil\b",
        r"\bthe jornal brasil\b",
        r"\btop ?five ?tv\b",
        r"\bceticismo pol[íi]tico\b",
    ],
    "call_to_action": [  # "read also", "watch", "share", "click", ...
        r"\bleia (?:também|tambem|mais)\b",
        r"\bveja (?:também|tambem|mais)\b",
        r"\bassista\b",
        r"\bcompartilhe\b",
        r"\bclique\b",
        r"\bnavegue pelas setas\b",
        r"\breprodu[çc][ãa]o\b",
    ],
}
URL_PATTERNS = [r"https?://\S+", r"www\.\S+"]
SIGNATURE = r"\s*\([^()]{3,60}\)\s*$"  # author signature in parentheses at the end

CONDITIONS = {
    "base": {"groups": [], "signature": False},
    "temporal": {"groups": ["temporal"], "signature": False},
    "outlet": {"groups": ["outlet"], "signature": False},
    "call_to_action": {"groups": ["call_to_action"], "signature": False},
    "signature": {"groups": [], "signature": True},
    "all": {"groups": ["temporal", "outlet", "call_to_action"], "signature": True},
}
ALL_MARKER_GROUPS = ["temporal", "outlet", "call_to_action"]
N_SEEDS = 5
WORD = re.compile(r"\w+", re.UNICODE)


def clean(text: str, groups: list[str], signature: bool) -> str:
    if signature:
        text = re.sub(SIGNATURE, "", text)
    for g in groups:
        if g == "outlet":  # links first, otherwise an outlet name would split the URL
            for pat in URL_PATTERNS:
                text = re.sub(pat, " ", text, flags=FLAGS)
        for pat in GROUPS[g]:
            text = re.sub(pat, " ", text, flags=FLAGS)
    return text


def _spans(text: str, groups: list[str]) -> set[str]:
    """Expressions (lowercased) matched by the groups' markers in the text."""
    found = set()
    for g in groups:
        for pat in GROUPS[g]:
            for m in re.finditer(pat, text, flags=FLAGS):
                found.add(" ".join(m.group(0).lower().split()))
    return found


def _doc_freq(texts: pd.Series) -> Counter:
    df: Counter = Counter()
    for t in texts:
        df.update({w.lower() for w in WORD.findall(t)})
    return df


def _bucket(n: int) -> int:
    return int(np.log2(max(n, 1)))


def _control_words(texts: pd.Series, groups: list[str], seed: int) -> list[str]:
    """Draw one word per marker expression, with similar document frequency."""
    span_df: Counter = Counter()
    for t in texts:
        span_df.update(_spans(t, groups))
    word_df = _doc_freq(texts)
    marker_words = {w for s in span_df for w in s.split()}
    by_bucket: dict[int, list[str]] = {}
    for w, n in sorted(word_df.items()):  # sorted: candidate order must not depend on the hash seed
        if w not in marker_words and len(w) > 1 and not w.isdigit():
            by_bucket.setdefault(_bucket(n), []).append(w)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for _, n in sorted(span_df.items()):
        b = _bucket(n)
        pool = [w for w in by_bucket.get(b, []) if w not in chosen]
        # if the bucket is exhausted, use the nearest one
        step = 1
        while not pool and step < 20:
            pool = [w for bb in (b - step, b + step) for w in by_bucket.get(bb, []) if w not in chosen]
            step += 1
        chosen.append(pool[rng.integers(len(pool))])
    return chosen


def _remove_words(texts: pd.Series, words: list[str]) -> pd.Series:
    pat = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", FLAGS)
    return texts.map(lambda t: pat.sub(" ", t))


def _prevalence(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, cfg in CONDITIONS.items():
        if name == "base":
            continue
        for label, cls in ((1, "fake"), (0, "true")):
            sub = df[df["label"] == label]["text"]
            if cfg["groups"]:
                has = sub.map(lambda t: bool(_spans(t, cfg["groups"])))
            else:
                has = sub.map(lambda t: bool(re.search(SIGNATURE, t)))
            if name == "all":
                has = has | sub.map(lambda t: bool(re.search(SIGNATURE, t)))
            rows.append({"condition": name, "class": cls, "pct_docs_with_marker": 100 * has.mean()})
    return pd.DataFrame(rows)


def e7() -> pd.DataFrame:
    print("\n=== E7: removal of style markers (normalized texts) ===")
    df = load_corpus("normalized")
    y, folds = df["label"].to_numpy(), assign_folds(df["pair_id"])
    texts = df["text"]
    RESULTS.mkdir(parents=True, exist_ok=True)

    prev = _prevalence(df)
    prev.to_csv(RESULTS / "e7_prevalence.csv", index=False, float_format="%.2f")
    print("\n% of articles with at least one marker, per class:")
    print(prev.pivot(index="condition", columns="class", values="pct_docs_with_marker")
          .round(1).to_string())

    rows, oof = [], {}
    for cond, cfg in CONDITIONS.items():
        cleaned = texts.map(lambda t: clean(t, cfg["groups"], cfg["signature"]))
        n_removed = 1 - cleaned.map(lambda t: len(WORD.findall(t))).sum() / texts.map(
            lambda t: len(WORD.findall(t))).sum()
        for mname, make in (("LinearSVM", linear_svm), ("NaiveBayes", naive_bayes)):
            print(f"  [{cond}] {mname}...", flush=True)
            res = cross_validate(make, cleaned, y, folds)
            rows.append({"condition": cond, "model": mname, "pct_words_removed": 100 * n_removed,
                         **summarize(res.per_fold)})
            oof[(cond, mname)] = res.oof_pred
    summary = pd.DataFrame(rows)

    # Control: remove the same number of randomly drawn words (same document frequency).
    ctrl_rows = []
    for cond, cfg in CONDITIONS.items():
        if not cfg["groups"]:
            continue
        accs = []
        for seed in range(N_SEEDS):
            words = _control_words(texts, cfg["groups"], seed)
            cleaned = _remove_words(texts, words)
            res = cross_validate(linear_svm, cleaned, y, folds)
            accs.append(res.per_fold["accuracy"].mean())
            print(f"  [control {cond}] seed {seed}: {accs[-1]:.4f} ({len(words)} words)", flush=True)
        ctrl_rows.append({"condition": cond, "n_words_removed": len(words),
                          "control_acc_mean": np.mean(accs), "control_acc_std": np.std(accs, ddof=1)})
    ctrl = pd.DataFrame(ctrl_rows)

    base = summary[(summary.condition == "base") & (summary.model == "LinearSVM")]["accuracy_mean"].iloc[0]
    ctrl["control_drop"] = base - ctrl["control_acc_mean"]
    summary["drop_vs_base"] = summary.apply(
        lambda r: summary[(summary.condition == "base") & (summary.model == r.model)]["accuracy_mean"].iloc[0]
        - r["accuracy_mean"], axis=1)
    summary = summary.merge(
        ctrl[["condition", "control_drop"]].assign(model="LinearSVM"), on=["condition", "model"], how="left")

    mc = mcnemar(y, oof[("base", "LinearSVM")], oof[("all", "LinearSVM")])
    summary.to_csv(RESULTS / "e7_style_markers.csv", index=False, float_format="%.4f")
    ctrl.to_csv(RESULTS / "e7_control.csv", index=False, float_format="%.4f")
    pd.DataFrame([mc]).to_csv(RESULTS / "e7_mcnemar_base_vs_all.csv", index=False)

    show = summary[["condition", "model", "pct_words_removed", "accuracy_mean", "accuracy_std",
                    "drop_vs_base", "control_drop"]]
    print("\n### E7 - accuracy after removing the markers")
    print(show.to_string(index=False, float_format="%.4f"))
    print("\nControl (SVM; 5 draws):\n" + ctrl.to_string(index=False, float_format="%.4f"))
    print(f"\nMcNemar SVM base vs. all markers removed: {mc}")
    return summary


# =============================================================================
# E8: where is the remaining signal? Layered removal (function words, proper
# names and the E7 markers), with a control by randomly drawn words.
# =============================================================================
N_FUNCTION_WORDS = 150
SENT_END = ".!?\n\"“”:"


def _function_words(texts: pd.Series, n: int = N_FUNCTION_WORDS) -> list[str]:
    """The n words with the highest document frequency. Does not use the labels.

    Ties are broken by the first document in which the word appears, then
    alphabetically, so the list does not depend on Python's hash seed.
    """
    df: Counter = Counter()
    first: dict[str, int] = {}
    for i, t in enumerate(texts):
        for w in {w.lower() for w in WORD.findall(t)}:
            df[w] += 1
            first.setdefault(w, i)
    return sorted(df, key=lambda w: (-df[w], first[w], w))[:n]


def _remove_function_words(texts: pd.Series, words: list[str]) -> pd.Series:
    return _remove_words(texts, words)


def _keep_only_words(texts: pd.Series, words: list[str]) -> pd.Series:
    keep = set(words)
    return texts.map(lambda t: " ".join(w for w in WORD.findall(t.lower()) if w in keep))


def _strip_names(text: str, removed: set[str] | None = None) -> str:
    """Remove capitalized words that are not at the start of a sentence (names, acronyms, outlets).

    Heuristic: a name at the start of a sentence is not detected.
    """
    out, last = [], 0
    for m in WORD.finditer(text):
        w = m.group(0)
        if len(w) > 1 and w[0].isupper():
            i = m.start() - 1
            while i >= 0 and text[i] in " \t":
                i -= 1
            if not (i < 0 or text[i] in SENT_END):
                out.append(text[last:m.start()])
                out.append(" ")
                last = m.end()
                if removed is not None:
                    removed.add(w.lower())
    out.append(text[last:])
    return "".join(out)


def content_only(texts: pd.Series, function_words: list[str]) -> pd.Series:
    """Texts without the E7 markers, proper names and the most frequent words (E8)."""
    no_markers = texts.map(lambda t: clean(t, ALL_MARKER_GROUPS, True))
    return _remove_function_words(no_markers.map(lambda t: _strip_names(t)), function_words)


def _control_types(type_df: Counter, word_df: Counter, exclude: set[str], seed: int) -> list[str]:
    """Draw one word for each removed type, with similar document frequency."""
    by_bucket: dict[int, list[str]] = {}
    for w, n in sorted(word_df.items()):  # sorted: candidate order must not depend on the hash seed
        if w not in exclude and len(w) > 1 and not w.isdigit():
            by_bucket.setdefault(_bucket(n), []).append(w)
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    chosen: list[str] = []
    for _, n in sorted(type_df.items()):
        b, step, pool = _bucket(n), 0, []
        while not pool and step < 20:
            buckets = [b] if step == 0 else [b - step, b + step]
            pool = [w for bb in buckets for w in by_bucket.get(bb, []) if w not in used]
            step += 1
        w = pool[rng.integers(len(pool))]
        used.add(w)
        chosen.append(w)
    return chosen


def _top_terms(texts: pd.Series, y: np.ndarray, k: int = 20) -> pd.DataFrame:
    model = linear_svm().fit(texts, y)
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vocab, coef = vec.get_feature_names_out(), clf.coef_.ravel()
    order = np.argsort(coef)
    idx = np.concatenate([order[-k:][::-1], order[:k]])
    return pd.DataFrame({"term": vocab[idx], "weight": coef[idx],
                         "pushes_to": np.where(coef[idx] > 0, "fake", "true")})


def e8() -> pd.DataFrame:
    print("\n=== E8: layered removal (normalized texts) ===")
    df = load_corpus("normalized")
    y, folds = df["label"].to_numpy(), assign_folds(df["pair_id"])
    texts = df["text"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    word_df = _doc_freq(texts)
    func = _function_words(texts)
    print(f"  function words (top {N_FUNCTION_WORDS} by document frequency): {func[:20]} ...")

    names_removed: set[str] = set()
    no_names = texts.map(lambda t: _strip_names(t, names_removed))
    name_df: Counter = Counter()
    for t in texts:
        seen: set[str] = set()
        _strip_names(t, seen)
        name_df.update(seen)
    no_markers = texts.map(lambda t: clean(t, ALL_MARKER_GROUPS, True))
    only_content = content_only(texts, func)

    conds = {
        "base": texts,
        "no markers (E7)": no_markers,
        "no function words": _remove_function_words(texts, func),
        "no proper names": no_names,
        "no markers+function words+names": only_content,
        "function words only": _keep_only_words(texts, func),
    }
    n_words = texts.map(lambda t: len(WORD.findall(t))).sum()

    rows, oof = [], {}
    for name, ctexts in conds.items():
        kept = 100 * ctexts.map(lambda t: len(WORD.findall(t))).sum() / n_words
        for mname, make in (("LinearSVM", linear_svm), ("NaiveBayes", naive_bayes)):
            print(f"  [{name}] {mname}...", flush=True)
            res = cross_validate(make, ctexts, y, folds)
            rows.append({"condition": name, "model": mname, "pct_words_kept": kept,
                         **summarize(res.per_fold)})
            oof[(name, mname)] = res.oof_pred
    summary = pd.DataFrame(rows)
    base = {m: summary[(summary.condition == "base") & (summary.model == m)]["accuracy_mean"].iloc[0]
            for m in ("LinearSVM", "NaiveBayes")}
    summary["drop_vs_base"] = summary.apply(lambda r: base[r.model] - r["accuracy_mean"], axis=1)

    # Control for the removal of names: same number of types, same document frequency.
    accs = []
    for seed in range(N_SEEDS):
        words = _control_types(name_df, word_df, names_removed, seed)
        res = cross_validate(linear_svm, _remove_words(texts, words), y, folds)
        accs.append(res.per_fold["accuracy"].mean())
        print(f"  [control names] seed {seed}: {accs[-1]:.4f} ({len(words)} types)", flush=True)
    ctrl = pd.DataFrame([{"condition": "no proper names", "n_types_removed": len(name_df),
                          "control_acc_mean": np.mean(accs), "control_acc_std": np.std(accs, ddof=1),
                          "control_drop": base["LinearSVM"] - np.mean(accs)}])

    summary.to_csv(RESULTS / "e8_layers.csv", index=False, float_format="%.4f")
    ctrl.to_csv(RESULTS / "e8_control.csv", index=False, float_format="%.4f")
    terms = _top_terms(only_content, y)
    terms.to_csv(RESULTS / "e8_top_terms_content_only.csv", index=False, float_format="%.4f")
    mc = mcnemar(y, oof[("base", "LinearSVM")], oof[("no markers+function words+names", "LinearSVM")])
    pd.DataFrame([mc]).to_csv(RESULTS / "e8_mcnemar_base_vs_content_only.csv", index=False)

    print("\n### E8 - accuracy per layer")
    print(summary[["condition", "model", "pct_words_kept", "accuracy_mean", "accuracy_std",
                   "drop_vs_base"]].to_string(index=False, float_format="%.4f"))
    print("\nControl (SVM; 5 draws):\n" + ctrl.to_string(index=False, float_format="%.4f"))
    print(f"\nMcNemar SVM base vs. content only: {mc}")
    print("\nTop-weighted terms of the SVM trained only on what is left:")
    print(terms.to_string(index=False, float_format="%.3f"))
    return summary
