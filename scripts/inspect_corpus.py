"""Exploratory inspection of the Fake.Br Corpus (standard library only).

Looks for artifacts that a classifier could use as a shortcut: date format,
"None" values, author signature at the end of the text, title separated by a
TAB on the first line, source domains, etc.

Usage:  python scripts/inspect_corpus.py
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1] / "data" / "Fake.br-Corpus"
FULL = ROOT / "full_texts"
NORM = ROOT / "size_normalized_texts"

META_FIELDS = 25


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for label in ("fake", "true"):
        meta_dir = FULL / f"{label}-meta-information"
        n_lines, cats, date_fmt, none_fields, domains = Counter(), Counter(), Counter(), Counter(), Counter()
        for p in meta_dir.glob("*-meta.txt"):
            lines = read(p).splitlines()
            n_lines[len(lines)] += 1
            if len(lines) < 4:
                continue
            cats[lines[2].strip()] += 1
            d = lines[3].strip()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
                date_fmt["YYYY-MM-DD"] += 1
            elif re.fullmatch(r"\d{2}/\d{2}/\d{4}", d):
                date_fmt["DD/MM/YYYY"] += 1
            else:
                date_fmt[f"other:{d[:15]}"] += 1
            for i, v in enumerate(lines[4:], start=4):
                if v.strip() in ("None", ""):
                    none_fields[i] += 1
            domains[urlparse(lines[1].strip()).netloc.replace("www.", "")] += 1

        text_dir = FULL / label
        n = tab_title = sig_end = 0
        for p in text_dir.glob("*.txt"):
            t = read(p)
            n += 1
            first = t.splitlines()[0] if t else ""
            tab_title += first.rstrip("\n").endswith("\t")
            sig_end += bool(re.search(r"\([^()]{3,60}\)\s*$", t))
        norm_sig = sum(
            bool(re.search(r"\([^()]{3,60}\)\s*$", read(p))) for p in (NORM / label).glob("*.txt")
        )

        print(f"\n===== {label.upper()} ({n} texts) =====")
        print("lines per meta file:", dict(n_lines))
        print("categories:", dict(cats.most_common()))
        print("date format:", dict(date_fmt.most_common(5)))
        print("'None'/empty fields (line index: count):", dict(none_fields))
        print("top domains:", domains.most_common(8))
        print(f"first line ends with TAB (title): {tab_title}")
        print(f"full text ends with '(...)': {sig_end}")
        print(f"normalized text ends with '(...)': {norm_sig}")


if __name__ == "__main__":
    main()
