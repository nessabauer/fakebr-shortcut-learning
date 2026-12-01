"""Generate notebooks/e11_bertimbau_bias_colab.ipynb (BERTimbau on the bias tests).

Usage:  python scripts/build_e11_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "e11_bertimbau_bias_colab.ipynb"

MD_INTRO = """# E11 - BERTimbau on the bias tests (Google Colab)

Repeats with BERTimbau three tests that had only been run with TF-IDF, on the **normalized** texts:

| Part | Test | Trainings | Approx. time (T4) |
|---|---|---|---|
| A | E7: without the style markers (dating, outlets, calls to action, signatures) | 5 | ~18 min |
| B | E8: content only (no markers, no 150 most frequent words, no proper names) | 5 | ~18 min |
| C | E9: train with true news from one outlet (G1 or Estadão) and test on the other | 20 (smaller) | ~30 min |

Same hyperparameters and folds as E4.

**Steps**
1. `Runtime > Change runtime type > GPU (T4)`.
2. `Runtime > Run all`.
3. When the upload cell asks, upload the two files from the project's `notebooks/` folder: `e11_inputs.csv.gz` and `e11_e9_splits.json` (generate them with `python scripts/make_e11_inputs.py`).
4. At the end, the browser downloads the results (allow multiple downloads). Put them in the project's `notebooks/` folder and run `python scripts/process_e11.py`.

**If Colab disconnects:** progress is saved after every training. Reconnect, run everything again and upload the two files again; finished parts are skipped **if** the session was not reset. If it was, download the partial files first (last cell) or run only the missing part by changing `RUN_A`, `RUN_B`, `RUN_C`."""

CELL_SETUP = """!pip install -q transformers scikit-learn
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

CELL_CONFIG = """# ---------------- Configuration (same as E4) ----------------
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 2
LR = 2e-5
WARMUP = 0.1
SEED = 42

RUN_A = True   # E7: no markers
RUN_B = True   # E8: content only
RUN_C = True   # E9: outlet swap
E9_REPS = 5    # repetitions per E9 condition (5 = same as TF-IDF; 3 saves ~12 min)"""

CELL_UPLOAD = """import json, os
import numpy as np
import pandas as pd

need = ["e11_inputs.csv.gz", "e11_e9_splits.json"]
if not all(os.path.exists(f) for f in need):
    from google.colab import files
    print("Upload the two files:", need)
    files.upload()
assert all(os.path.exists(f) for f in need), f"Missing files: {[f for f in need if not os.path.exists(f)]}"

data = pd.read_csv("e11_inputs.csv.gz").sort_values(["pair_id", "label"]).reset_index(drop=True)
splits = json.load(open("e11_e9_splits.json", encoding="utf-8"))
for c in ["text_norm", "text_no_markers", "text_content_only"]:
    data[c] = data[c].fillna("")
print(data.shape, "| folds:", np.bincount(data["fold"]), "| E9:", len(splits["runs"]), "runs")
assert data.shape[0] == 7196"""

CELL_TRAIN = """import random, time
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "Enable the GPU in Colab before continuing."
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def encode(texts, labels=None):
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
    tensors = [enc["input_ids"], enc["attention_mask"]]
    if labels is not None:
        tensors.append(torch.tensor(np.asarray(labels), dtype=torch.long))
    return TensorDataset(*tensors)

@torch.no_grad()
def predict_proba(model, texts):
    model.eval()
    probs = []
    for ids, mask in DataLoader(encode(texts), batch_size=64):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)

def train(texts, labels, seed):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    loader = DataLoader(encode(texts, labels), batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = len(loader) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    for epoch in range(EPOCHS):
        t0, running = time.time(), 0.0
        for ids, mask, y in loader:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            running += loss.item()
        print(f"    epoch {epoch + 1}: loss {running / len(loader):.4f} ({time.time() - t0:.0f}s)")
    return model

def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "recall_fake": recall_score(y, pred, pos_label=1), "roc_auc": roc_auc_score(y, prob)}"""

CELL_AB = """# Parts A and B: 5-fold cross-validation, same folds and seeds as E4.
y_all = data["label"].to_numpy()
folds = data["fold"].to_numpy()

def run_condition(tag, column):
    out_file = f"bertimbau_{tag}.csv"
    if os.path.exists(out_file):
        done = pd.read_csv(out_file)
    else:
        done = data[["pair_id", "label"]].assign(pred=-1, score=np.nan)
    texts = data[column].to_numpy()
    for k in range(5):
        te = np.where(folds == k)[0]
        if done.loc[te, "pred"].ge(0).all():
            print(f"[{tag}] fold {k}: already done, skipping"); continue
        tr = np.where(folds != k)[0]
        print(f"[{tag}] fold {k}: train {len(tr)}, test {len(te)}")
        model = train(texts[tr], y_all[tr], seed=SEED + k)
        prob = predict_proba(model, texts[te])
        done.loc[te, "score"] = prob
        done.loc[te, "pred"] = (prob >= 0.5).astype(int)
        done.to_csv(out_file, index=False, float_format="%.6f")
        print("   ", {m: round(v, 4) for m, v in metrics(y_all[te], prob).items()})
        del model; torch.cuda.empty_cache()
    return done

if RUN_A:
    run_condition("no_markers", "text_no_markers")
if RUN_B:
    run_condition("content_only", "text_content_only")"""

CELL_C = """# Part C: E9, swapping the outlet of the true news (962 training pairs in every run).
if RUN_C:
    out_file = "bertimbau_e9.csv"
    rows = pd.read_csv(out_file).to_dict("records") if os.path.exists(out_file) else []
    done = {(r["train"], r["test"], r["kind"], r["rep"]) for r in rows}
    for run in splits["runs"]:
        key = (run["train"], run["test"], run["kind"], run["rep"])
        if run["rep"] >= E9_REPS or key in done:
            continue
        tr = data[data["pair_id"].isin(run["train_pairs"])]
        te = data[data["pair_id"].isin(run["test_pairs"])]
        print(f"[E9] train {run['train']} -> test {run['test']} ({run['kind']}, rep {run['rep']}): "
              f"{len(tr)} training texts, {len(te)} test texts")
        model = train(tr["text_norm"].to_numpy(), tr["label"].to_numpy(), seed=SEED + run["rep"])
        prob = predict_proba(model, te["text_norm"].to_numpy())
        m = metrics(te["label"].to_numpy(), prob)
        rows.append({"train": run["train"], "test": run["test"], "kind": run["kind"], "rep": run["rep"], **m})
        pd.DataFrame(rows).to_csv(out_file, index=False, float_format="%.6f")
        print("   ", {k: round(v, 4) for k, v in m.items()})
        del model; torch.cuda.empty_cache()
    res = pd.DataFrame(rows)
    print(res.groupby(["train", "test", "kind"])[["accuracy", "recall_fake"]].agg(["mean", "std", "count"]).round(4))"""

CELL_DOWNLOAD = """# Download the results (also works to save partial results).
outs = [f for f in ["bertimbau_no_markers.csv", "bertimbau_content_only.csv", "bertimbau_e9.csv"] if os.path.exists(f)]
for f in outs:
    d = pd.read_csv(f)
    if "pred" in d:
        print(f, "| complete folds:", sorted(set(folds[d["pred"].to_numpy() >= 0])))
    else:
        print(f, "| runs:", len(d))
try:
    from google.colab import files
    for f in outs:
        files.download(f)
except ImportError:
    print("Files saved:", outs)"""


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main() -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": MD_INTRO.splitlines(keepends=True)},
            code(CELL_SETUP), code(CELL_CONFIG), code(CELL_UPLOAD), code(CELL_TRAIN),
            code(CELL_AB), code(CELL_C), code(CELL_DOWNLOAD),
        ],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook written: {OUT}")


if __name__ == "__main__":
    main()
