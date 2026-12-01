"""Test the E11 notebook locally, without a GPU.

Runs the configuration, data and training cells of the notebook, replacing
BERTimbau with a fast TF-IDF + SVM, to check that the loops, partial saving,
resuming and output files work, and that the E9 splits reproduce the local
E7, E8 and E9 numbers.

Usage:  python scripts/test_e11_notebook.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "e11_bertimbau_bias_colab.ipynb"


def main() -> None:
    cells = ["".join(c["source"]) for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    for i, c in enumerate(cells):
        py = "\n".join("#" + ln if ln.lstrip().startswith("!") else ln for ln in c.splitlines())
        compile(py, f"cell{i}", "exec")
    print("all cells compile")

    from fakebr.models import linear_svm

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("e11_inputs.csv.gz", "e11_e9_splits.json"):
            (Path(tmp) / f).write_bytes((ROOT / "notebooks" / f).read_bytes())
        os.chdir(tmp)
        try:
            ns: dict = {}
            exec(cells[1], ns)          # configuration
            exec(cells[2], ns)          # data
            # Replace training with an SVM (same interface).
            ns["train"] = lambda texts, labels, seed: linear_svm().fit(list(texts), labels)
            ns["predict_proba"] = lambda model, texts: 1 / (1 + np.exp(-model.decision_function(list(texts))))
            from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
            def metrics(y, prob):
                pred = (prob >= 0.5).astype(int)
                return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
                        "recall_fake": recall_score(y, pred, pos_label=1), "roc_auc": roc_auc_score(y, prob)}
            ns["metrics"] = metrics
            ns["torch"] = type("T", (), {"cuda": type("C", (), {"empty_cache": staticmethod(lambda: None)})})
            exec(cells[4], ns)          # parts A and B
            exec(cells[4], ns)          # again: must skip everything
            exec(cells[5], ns)          # part C
            no_markers = pd.read_csv("bertimbau_no_markers.csv")
            content = pd.read_csv("bertimbau_content_only.csv")
            e9 = pd.read_csv("bertimbau_e9.csv")
        finally:
            os.chdir(cwd)

    y = no_markers["label"].to_numpy()
    print(f"A (SVM instead of BERT): accuracy {np.mean(no_markers['pred'] == y):.4f}  (local E7: 0.9312)")
    print(f"B (SVM instead of BERT): accuracy {np.mean(content['pred'] == y):.4f}  (local E8: 0.8897)")
    g = e9.groupby(["train", "test", "kind"])["accuracy"].mean().round(4)
    print("C (SVM instead of BERT), compare with local E9 (0.9391/0.9030 and 0.9252/0.8561):")
    print(g.to_string())


if __name__ == "__main__":
    main()
