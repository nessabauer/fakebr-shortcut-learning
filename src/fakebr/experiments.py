"""Experiments E1, E2, E3, E5 and E6 (E4, BERTimbau, is in the Colab notebook).

All of them use the same 5 pair-grouped folds (`evaluation.assign_folds`).
Results are written to `results/`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import PROJECT_ROOT, load_corpus  # noqa: E402
from .evaluation import (  # noqa: E402
    assign_folds,
    cross_validate,
    metrics,
    pairwise_mcnemar,
    summarize,
)
from .features import (  # noqa: E402
    LINGUISTIC_META_FEATURES,
    length_feature,
    links_missing_indicator,
    surface_features,
)
from .models import FEATURE_MODELS, TEXT_MODELS, linear_svm, naive_bayes  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
PRED_DIR = RESULTS / "predictions"
# Category names as they appear in the corpus metadata.
BIG_CATEGORIES = ["politica", "tv_celebridades", "sociedade_cotidiano"]

_cache: dict[str, pd.DataFrame] = {}


# --------------------------------------------------------------------------- utilities
def corpus(version: str) -> pd.DataFrame:
    if version not in _cache:
        _cache[version] = load_corpus(version)
    return _cache[version]


def _paired_versions() -> tuple[pd.DataFrame, pd.DataFrame]:
    full, norm = corpus("full"), corpus("normalized")
    same = (full["pair_id"].to_numpy() == norm["pair_id"].to_numpy()).all() and (
        full["label"].to_numpy() == norm["label"].to_numpy()
    ).all()
    if not same:
        raise RuntimeError("The full and normalized versions are not aligned.")
    return full, norm


def _save(df: pd.DataFrame, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    df.to_csv(path, index=False, float_format="%.4f")
    return path


def _save_predictions(tag: str, df: pd.DataFrame, pred, score) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {"pair_id": df["pair_id"], "label": df["label"], "pred": pred, "score": score}
    )
    out.to_csv(PRED_DIR / f"{tag}.csv", index=False, float_format="%.6f")


def _print_table(title: str, table: pd.DataFrame, cols: list[str]) -> None:
    print(f"\n### {title}")
    show = table.copy()
    for c in cols:
        if f"{c}_mean" in show:
            show[c] = show[f"{c}_mean"].map("{:.3f}".format) + " ± " + show[f"{c}_std"].map(
                "{:.3f}".format
            )
    keep = [c for c in show.columns if not c.endswith(("_mean", "_std"))]
    print(show[keep].to_string(index=False))


MAIN_METRICS = ["accuracy", "f1_macro", "roc_auc"]


def _run_text_models(version_tag: str, X, y, folds, df, X_alt=None, alt_tag=None):
    summary, per_fold, preds, alt_summary = [], [], {}, []
    for name, make in TEXT_MODELS.items():
        print(f"  [{version_tag}] {name}...", flush=True)
        res = cross_validate(make, X, y, folds, X_alt_test=X_alt)
        summary.append({"version": version_tag, "model": name, **summarize(res.per_fold)})
        per_fold.append(res.per_fold.assign(version=version_tag, model=name))
        preds[name] = res.oof_pred
        _save_predictions(f"{version_tag}_{name}", df, res.oof_pred, res.oof_score)
        if X_alt is not None:
            alt_summary.append({"version": alt_tag, "model": name, **summarize(res.alt_per_fold)})
            per_fold.append(res.alt_per_fold.assign(version=alt_tag, model=name))
            _save_predictions(f"{alt_tag}_{name}", df, res.alt_oof_pred, res.alt_oof_score)
    return (
        pd.DataFrame(summary),
        pd.concat(per_fold, ignore_index=True),
        preds,
        pd.DataFrame(alt_summary) if alt_summary else None,
    )


# --------------------------------------------------------------------------- E1
def e1() -> pd.DataFrame:
    """E1: TF-IDF + NB / SVM / RF on the full texts."""
    print("\n=== E1: full texts ===")
    df = corpus("full")
    y, folds = df["label"].to_numpy(), assign_folds(df["pair_id"])
    summary, per_fold, preds, _ = _run_text_models("full", df["text"], y, folds, df)
    _save(summary, "e1_full_summary.csv")
    _save(per_fold, "e1_full_per_fold.csv")
    mc = pairwise_mcnemar(y, preds)
    _save(mc, "e1_full_mcnemar.csv")
    _print_table("E1 - full texts (5 pair-grouped folds)", summary, MAIN_METRICS)
    print("\nMcNemar between models:\n" + mc.to_string(index=False))
    return summary


# --------------------------------------------------------------------------- E2
def e2() -> pd.DataFrame:
    """E2: the same models on the size-normalized texts.

    E2a: train and test on the normalized texts.
    E2b: train on the full texts and test on the normalized ones (same folds).
         Measures how much a model trained with the length bias depends on it.
    """
    print("\n=== E2: size-normalized texts ===")
    full, norm = _paired_versions()
    y, folds = norm["label"].to_numpy(), assign_folds(norm["pair_id"])

    s_a, pf_a, preds_a, _ = _run_text_models("normalized", norm["text"], y, folds, norm)
    _, pf_b, _, s_b = _run_text_models(
        "full", full["text"], y, folds, full, X_alt=norm["text"], alt_tag="train_full_test_norm"
    )
    summary = pd.concat([s_a, s_b], ignore_index=True)
    per_fold = pd.concat([pf_a, pf_b[pf_b["version"] == "train_full_test_norm"]], ignore_index=True)
    _save(summary, "e2_normalized_summary.csv")
    _save(per_fold, "e2_normalized_per_fold.csv")
    mc = pairwise_mcnemar(y, preds_a)
    _save(mc, "e2_normalized_mcnemar.csv")
    _print_table("E2 - normalized (E2a) and train full / test normalized (E2b)", summary, MAIN_METRICS)
    print("\nMcNemar between models (E2a):\n" + mc.to_string(index=False))
    return summary


# --------------------------------------------------------------------------- E3
def e3() -> pd.DataFrame:
    """E3: classifiers that do not look at the vocabulary."""
    print("\n=== E3: length/style/metadata features only ===")
    full, norm = _paired_versions()
    y, folds = full["label"].to_numpy(), assign_folds(full["pair_id"])

    feature_sets = {
        ("full", "length_only"): length_feature(full["text"]),
        ("full", "surface"): surface_features(full["text"]),
        ("full", "corpus_linguistic_meta"): full[LINGUISTIC_META_FEATURES],
        ("full", "artifact_n_links_is_none"): links_missing_indicator(full),
        ("normalized", "length_only"): length_feature(norm["text"]),
        ("normalized", "surface"): surface_features(norm["text"]),
    }

    rows, per_fold = [], []
    for (version, fset), X in feature_sets.items():
        models = {"LogReg": FEATURE_MODELS["LogReg"]} if fset.startswith("artifact") else FEATURE_MODELS
        for name, make in models.items():
            print(f"  [{version}/{fset}] {name}...", flush=True)
            res = cross_validate(make, X, y, folds)
            rows.append(
                {"version": version, "features": fset, "n_features": X.shape[1], "model": name,
                 **summarize(res.per_fold)}
            )
            per_fold.append(res.per_fold.assign(version=version, features=fset, model=name))
            _save_predictions(f"e3_{version}_{fset}_{name}", full, res.oof_pred, res.oof_score)

    summary = pd.DataFrame(rows)
    _save(summary, "e3_features_summary.csv")
    _save(pd.concat(per_fold, ignore_index=True), "e3_features_per_fold.csv")

    # Descriptive length statistics per class.
    desc = []
    for version, d in (("full", full), ("normalized", norm)):
        lens = length_feature(d["text"])["n_words"]
        for label, name in ((1, "fake"), (0, "true")):
            s = lens[d["label"] == label]
            desc.append({"version": version, "class": name, "mean_words": s.mean(),
                         "median_words": s.median(), "std_words": s.std()})
    desc = pd.DataFrame(desc)
    _save(desc, "e3_length_stats.csv")

    _print_table("E3 - features without vocabulary", summary, MAIN_METRICS)
    print("\nLength (words) per class:\n" + desc.to_string(index=False, float_format="%.1f"))
    return summary


# --------------------------------------------------------------------------- E5
def e5(top_k: int = 25) -> pd.DataFrame:
    """E5: highest-weight terms of the linear SVM (trained on the whole corpus)."""
    print("\n=== E5: what the linear SVM learned ===")
    out = []
    for version in ("full", "normalized"):
        df = corpus(version)
        model = linear_svm().fit(df["text"], df["label"])
        vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
        vocab = vec.get_feature_names_out()
        coef = clf.coef_.ravel()

        X = vec.transform(df["text"])
        present = (X > 0).astype(np.float32)
        is_fake = df["label"].to_numpy() == 1
        df_fake = np.asarray(present[is_fake].mean(axis=0)).ravel()
        df_true = np.asarray(present[~is_fake].mean(axis=0)).ravel()

        order = np.argsort(coef)
        idx = np.concatenate([order[-top_k:][::-1], order[:top_k]])
        table = pd.DataFrame(
            {
                "version": version,
                "term": vocab[idx],
                "weight": coef[idx],
                "pushes_to": np.where(coef[idx] > 0, "fake", "true"),
                "doc_freq_fake": df_fake[idx],
                "doc_freq_true": df_true[idx],
            }
        )
        out.append(table)
        _plot_terms(table, version)
        print(f"\n[{version}] terms pushing most towards FAKE:")
        print(table[table.pushes_to == "fake"].head(15).to_string(index=False, float_format="%.3f"))
        print(f"\n[{version}] terms pushing most towards TRUE:")
        print(table[table.pushes_to == "true"].head(15).to_string(index=False, float_format="%.3f"))

    result = pd.concat(out, ignore_index=True)
    _save(result, "e5_top_terms.csv")
    return result


def _plot_terms(table: pd.DataFrame, version: str) -> None:
    t = table.sort_values("weight")
    fig, ax = plt.subplots(figsize=(7, 10))
    colors = np.where(t["weight"] > 0, "#c0392b", "#2471a3")
    ax.barh(t["term"], t["weight"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("linear SVM weight  (> 0: fake, < 0: true)")
    ax.set_title(f"Most discriminative terms ({version})")
    fig.tight_layout()
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / f"e5_top_terms_{version}.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- E6
def e6() -> pd.DataFrame:
    """E6: generalization to unseen categories (leave-one-category-out).

    For each large category, compares:
      * in_domain: accuracy on that category in the regular CV (training had
        examples of it);
      * out_of_domain: train on all other categories and test on it.
    """
    print("\n=== E6: category shift ===")
    rows = []
    for version in ("full", "normalized"):
        df = corpus(version)
        y, folds = df["label"].to_numpy(), assign_folds(df["pair_id"])
        cat = df["category"].to_numpy()
        for name, make in (("NaiveBayes", naive_bayes), ("LinearSVM", linear_svm)):
            print(f"  [{version}] {name}...", flush=True)
            cv = cross_validate(make, df["text"], y, folds)
            for c in BIG_CATEGORIES:
                m_in = cat == c
                in_dom = metrics(y[m_in], cv.oof_pred[m_in])
                model = make().fit(df["text"][~m_in], y[~m_in])
                out_pred = model.predict(df["text"][m_in])
                out_dom = metrics(y[m_in], out_pred)
                rows.append(
                    {
                        "version": version,
                        "model": name,
                        "held_out_category": c,
                        "n_test": int(m_in.sum()),
                        "acc_in_domain": in_dom["accuracy"],
                        "acc_out_of_domain": out_dom["accuracy"],
                        "f1_in_domain": in_dom["f1_macro"],
                        "f1_out_of_domain": out_dom["f1_macro"],
                    }
                )
    table = pd.DataFrame(rows)
    table["acc_drop"] = table["acc_in_domain"] - table["acc_out_of_domain"]
    _save(table, "e6_category_shift.csv")
    print("\n### E6 - leave-one-category-out")
    print(table.to_string(index=False, float_format="%.3f"))
    return table


from .ablation import e7, e8  # noqa: E402
from .robust import e9, e10  # noqa: E402

EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e5": e5, "e6": e6, "e7": e7, "e8": e8,
               "e9": e9, "e10": e10}
