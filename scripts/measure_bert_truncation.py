"""Measure how much of each text BERTimbau sees with the 256-token limit (E4).

Counts the BERTimbau tokenizer tokens (without [CLS]/[SEP]) of every article
and reports, per class and version, the median, the fraction of truncated
texts, and the accuracy of a threshold on the number of tokens the model
actually sees (min(n, 254)).

Requires `transformers` (not a project dependency). Usage:
    python scripts/measure_bert_truncation.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fakebr.data import load_corpus  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MAX_CONTENT = 254  # 256 minus [CLS] and [SEP]

tok = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")

for version in ("full", "normalized"):
    df = load_corpus(version)
    n = np.array([len(tok.tokenize(t)) for t in df["text"]])
    seen = np.minimum(n, MAX_CONTENT)
    fake = (df["label"] == 1).to_numpy()
    print(f"\n== {version} ==")
    for name, mask in (("fake", fake), ("true", ~fake)):
        print(f"{name:5s} median {np.median(n[mask]):7.0f} tokens | "
              f"truncated {np.mean(n[mask] > MAX_CONTENT):6.1%} | "
              f"median seen {np.median(seen[mask]):5.0f} | "
              f"seen whole {np.mean(n[mask] <= MAX_CONTENT):6.1%}")
    # best single threshold on the length seen by the model: "shorter = fake"
    best = max(np.mean((seen <= c) == fake) for c in np.unique(seen))
    print(f"accuracy of the best threshold on the length seen by BERT: {best:.3f}")
    # same threshold on the total length, for comparison
    best_full = max(np.mean((n <= c) == fake) for c in np.unique(n))
    print(f"accuracy of the best threshold on the total length in tokens: {best_full:.3f}")
