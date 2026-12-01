"""Process the results of the E11 notebook (BERTimbau on the bias tests).

Expects in notebooks/: bertimbau_no_markers.csv, bertimbau_content_only.csv
and bertimbau_e9.csv, and compares them with the original BERTimbau on the
normalized texts (results/predictions/bertimbau_normalized.csv) and with the
SVM (E7, E8, E9). Run `python -m fakebr run e8 e9` and `scripts/process_e4.py`
first.

Usage:  python scripts/process_e11.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from fakebr.evaluation import mcnemar

ROOT = Path(__file__).resolve().parents[1]
NB, RES = ROOT / "notebooks", ROOT / "results"

# Notebook output -> E8 condition of the SVM with the same texts.
CONDITIONS = {"no_markers": "no markers (E7)", "content_only": "no markers+function words+names"}


def load_preds(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path).sort_values(["pair_id", "label"]).reset_index(drop=True)
    if (d["pred"] < 0).any():
        sys.exit(f"{path.name} is incomplete: {(d['pred'] < 0).sum()} articles without a prediction")
    return d


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    base = load_preds(RES / "predictions" / "bertimbau_normalized.csv")
    y = base["label"].to_numpy()
    acc_base = (base["pred"].to_numpy() == y).mean()
    svm = pd.read_csv(RES / "e8_layers.csv")
    svm_acc = svm[svm.model == "LinearSVM"].set_index("condition")["accuracy_mean"]

    rows = []
    for tag, cond in CONDITIONS.items():
        f = NB / f"bertimbau_{tag}.csv"
        if not f.exists():
            print(f"(missing {f.name})"); continue
        d = load_preds(f)
        assert (d["pair_id"].to_numpy() == base["pair_id"].to_numpy()).all()
        acc = (d["pred"].to_numpy() == y).mean()
        mc = mcnemar(y, base["pred"].to_numpy(), d["pred"].to_numpy())
        rows.append({"condition": tag, "bert_original": acc_base, "bert_condition": acc,
                     "bert_drop": acc_base - acc, "svm_original": svm_acc["base"],
                     "svm_condition": svm_acc[cond], "svm_drop": svm_acc["base"] - svm_acc[cond],
                     **{f"mcnemar_{k}": v for k, v in mc.items()}})
        (RES / "predictions" / f"bertimbau_{tag}.csv").write_bytes(f.read_bytes())
    ab = pd.DataFrame(rows)
    if len(ab):
        ab.to_csv(RES / "e11_bertimbau_ablation.csv", index=False, float_format="%.6g")
        print("### E11 A/B (normalized)\n" + ab.to_string(index=False, float_format="%.4f"))

    f = NB / "bertimbau_e9.csv"
    if f.exists():
        e9 = pd.read_csv(f)
        g = e9.groupby(["train", "test", "kind"]).agg(acc=("accuracy", "mean"), acc_std=("accuracy", "std"),
                                                     recall_fake=("recall_fake", "mean"), n=("accuracy", "size"))
        rows = []
        svm9 = pd.read_csv(RES / "e9_cross_source.csv")
        svm9 = svm9[svm9.model == "LinearSVM"].set_index("test")
        for target in ("G1", "Estadão"):
            origin = "Estadão" if target == "G1" else "G1"
            same = g.loc[(target, target, "same_outlet")]
            cross = g.loc[(origin, target, "other_outlet")]
            rows.append({"train": origin, "test": target, "bert_same_outlet": same["acc"],
                         "bert_other_outlet": cross["acc"], "bert_drop": same["acc"] - cross["acc"],
                         "bert_recall_fake": cross["recall_fake"], "n_rep": int(cross["n"]),
                         "svm_same_outlet": svm9.loc[target, "acc_same_outlet"],
                         "svm_other_outlet": svm9.loc[target, "acc_other_outlet"],
                         "svm_drop": svm9.loc[target, "drop"]})
        c = pd.DataFrame(rows)
        c.to_csv(RES / "e11_bertimbau_e9.csv", index=False, float_format="%.4f")
        (RES / "e11_bertimbau_e9_runs.csv").write_bytes(f.read_bytes())
        print("\n### E11 C (outlet swap)\n" + c.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
