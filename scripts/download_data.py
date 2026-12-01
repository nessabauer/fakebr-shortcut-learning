"""Download the Fake.Br Corpus into data/Fake.br-Corpus (requires git).

Usage:  python scripts/download_data.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

URL = "https://github.com/roneysco/Fake.br-Corpus.git"
DEST = Path(__file__).resolve().parents[1] / "data" / "Fake.br-Corpus"


def main() -> None:
    if (DEST / "full_texts").exists():
        print(f"Corpus already present at {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", URL, str(DEST)], check=True)
    print(f"Corpus downloaded to {DEST}")


if __name__ == "__main__":
    sys.exit(main())
