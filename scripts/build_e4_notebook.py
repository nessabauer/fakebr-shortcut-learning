"""Generate notebooks/e4_bertimbau_colab.ipynb (BERTimbau fine-tuning, E4).

Usage:  python scripts/build_e4_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "e4_bertimbau_colab.ipynb"

MD_INTRO = """# E4 - BERTimbau on the Fake.Br Corpus (Google Colab)

Fine-tuning of `neuralmind/bert-base-portuguese-cased` on both versions of the corpus, with **the same 5 pair-grouped folds** used in the local experiments (E1, E2).

**Before running:** `Runtime > Change runtime type > GPU (T4)`.

Expected time on a T4: about 3 to 4 min per fold and version, ~35 min in total. For a quick test, use `FOLDS_TO_RUN = [0]`.

Output: `bertimbau_*.csv` files in the same format as `results/predictions/`. Put them in the project's `notebooks/` folder, run `python scripts/process_e4.py`, and compare with:

```
python -m fakebr compare results/predictions/full_LinearSVM.csv results/predictions/bertimbau_full.csv
```"""

CELL_SETUP = """!pip install -q transformers scikit-learn
!git clone --depth 1 https://github.com/roneysco/Fake.br-Corpus.git 2>/dev/null || echo 'corpus already downloaded'
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

CELL_CONFIG = """# ---------------- Configuration ----------------
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
MAX_LEN = 256        # tokens; longer texts are truncated
BATCH_SIZE = 16
EPOCHS = 2
LR = 2e-5
WARMUP = 0.1
N_FOLDS = 5
SEED = 42
FOLDS_TO_RUN = list(range(N_FOLDS))   # [0] for a quick test
VERSIONS_TO_RUN = ["full", "normalized"]
CORPUS_DIR = "Fake.br-Corpus\""""

CELL_DATA = """# Minimal copy of src/fakebr/data.py and evaluation.assign_folds.
# If you change anything there, change it here too, or the folds will no longer match.
from pathlib import Path
import numpy as np
import pandas as pd

VERSIONS = {"full": "full_texts", "normalized": "size_normalized_texts"}
LABELS = {"fake": 1, "true": 0}
root = Path(CORPUS_DIR)

def common_pair_ids():
    sets = []
    for name in LABELS:
        for folder in VERSIONS.values():
            sets.append({int(p.stem) for p in (root / folder / name).glob("*.txt")})
        meta = root / "full_texts" / f"{name}-meta-information"
        sets.append({int(p.stem.removesuffix("-meta")) for p in meta.glob("*-meta.txt")})
    return sorted(set.intersection(*sets))

def load_corpus(version):
    rows = []
    for pid in common_pair_ids():
        for name, label in LABELS.items():
            p = root / VERSIONS[version] / name / f"{pid}.txt"
            rows.append({"pair_id": pid, "label": label,
                         "text": p.read_text(encoding="utf-8-sig", errors="replace")})
    return pd.DataFrame(rows).sort_values(["pair_id", "label"]).reset_index(drop=True)

def assign_folds(pair_ids, n_folds=N_FOLDS, seed=SEED):
    pair_ids = np.asarray(pair_ids)
    uniq = np.sort(np.unique(pair_ids))
    perm = np.random.default_rng(seed).permutation(uniq)
    fold_of = {int(pid): i % n_folds for i, pid in enumerate(perm)}
    return np.array([fold_of[int(p)] for p in pair_ids])

data = {v: load_corpus(v) for v in VERSIONS}
assert (data["full"][["pair_id", "label"]].values == data["normalized"][["pair_id", "label"]].values).all()
folds = assign_folds(data["full"]["pair_id"])
print({v: d.shape for v, d in data.items()}, np.bincount(folds))  # expected: (7196, 3) and ~1439 per fold"""

CELL_TRAIN = """import random, time
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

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

def fold_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, prob)}"""

CELL_RUN = """# Train on each version. For the "full" version, the same model is also
# evaluated on the normalized texts of the test fold (E2b: train full / test normalized).
y_all = data["full"]["label"].to_numpy()
outputs = {}       # tag -> probability vector (NaN in folds that were not run)
per_fold = []
for version in VERSIONS_TO_RUN:
    tags = [f"bertimbau_{version}"] + (["bertimbau_train_full_test_norm"] if version == "full" else [])
    for t in tags:
        outputs[t] = np.full(len(y_all), np.nan)
    texts = data[version]["text"].to_numpy()
    for k in FOLDS_TO_RUN:
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        print(f"[{version}] fold {k}: train {len(tr)}, test {len(te)}")
        model = train(texts[tr], y_all[tr], seed=SEED + k)
        outputs[f"bertimbau_{version}"][te] = predict_proba(model, texts[te])
        per_fold.append({"tag": f"bertimbau_{version}", "fold": k, **fold_metrics(y_all[te], outputs[f"bertimbau_{version}"][te])})
        if version == "full":
            p = predict_proba(model, data["normalized"]["text"].to_numpy()[te])
            outputs["bertimbau_train_full_test_norm"][te] = p
            per_fold.append({"tag": "bertimbau_train_full_test_norm", "fold": k, **fold_metrics(y_all[te], p)})
        print("   ", per_fold[-1])
        del model; torch.cuda.empty_cache()
per_fold = pd.DataFrame(per_fold)
per_fold.groupby("tag")[["accuracy", "f1_macro", "roc_auc"]].agg(["mean", "std"]).round(4)"""

CELL_SAVE = """# Save in the format of results/predictions/ (only the rows of the folds that were run).
base = data["full"][["pair_id", "label"]]
files = []
for tag, prob in outputs.items():
    m = ~np.isnan(prob)
    out = base[m].assign(pred=(prob[m] >= 0.5).astype(int), score=prob[m])
    out.to_csv(f"{tag}.csv", index=False, float_format="%.6f")
    files.append(f"{tag}.csv")
per_fold.to_csv("e4_bertimbau_per_fold.csv", index=False, float_format="%.4f")
files.append("e4_bertimbau_per_fold.csv")
try:
    from google.colab import files as colab_files
    for f in files:
        colab_files.download(f)
except ImportError:
    print("Files saved:", files)"""


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main() -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": MD_INTRO.splitlines(keepends=True)},
            code(CELL_SETUP), code(CELL_CONFIG), code(CELL_DATA), code(CELL_TRAIN),
            code(CELL_RUN), code(CELL_SAVE),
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
