"""Check whether size_normalized_texts/N.txt matches full_texts/N.txt.

The IDs of the two folders are not identical, so for every ID present in
both this script checks whether the normalized text is a prefix (in words)
of the full text.

Usage:  python scripts/check_alignment.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "Fake.br-Corpus"
WORD = re.compile(r"\w+")


def words(p: Path) -> list[str]:
    # The normalized version replaces "1a" with "1ª" and removes the BOM and
    # line breaks; that is not misalignment, so it is neutralized first.
    t = p.read_text(encoding="utf-8", errors="replace").lower()
    t = t.replace("ª", "a").replace("º", "o").replace("°", "o")
    return WORD.findall(t)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for label in ("fake", "true"):
        full = {int(p.stem): p for p in (ROOT / "full_texts" / label).glob("*.txt")}
        norm = {int(p.stem): p for p in (ROOT / "size_normalized_texts" / label).glob("*.txt")}
        only_full, only_norm = sorted(full.keys() - norm.keys()), sorted(norm.keys() - full.keys())
        bad = []
        for i in sorted(full.keys() & norm.keys()):
            wf, wn = words(full[i]), words(norm[i])
            k = min(len(wn), len(wf), 30)
            # compare the first 30 words (normalization only cuts the end)
            if wf[:k] != wn[:k]:
                bad.append(i)
        print(f"[{label}] only in full: {only_full} | only in normalized: {only_norm} | "
              f"common IDs with a different start: {len(bad)} {bad[:20]}")
        for i in only_norm:
            wn = words(norm[i])[:30]
            match = [j for j, p in full.items() if words(p)[:30] == wn]
            print(f"   normalized/{label}/{i}.txt matches full/{label}/{match}.txt")


if __name__ == "__main__":
    main()
