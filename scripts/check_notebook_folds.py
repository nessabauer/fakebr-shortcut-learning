"""Check that the Colab notebook (E4) uses the same texts and folds as the local project.

Runs the configuration and data cells of the notebook locally and compares
them with `fakebr.data.load_corpus` and `fakebr.evaluation.assign_folds`.

Usage:  python scripts/check_notebook_folds.py
"""
from __future__ import annotations

import json
from pathlib import Path

from fakebr.data import CORPUS_DIR, load_corpus
from fakebr.evaluation import assign_folds

NB = Path(__file__).resolve().parents[1] / "notebooks" / "e4_bertimbau_colab.ipynb"


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code):
        # lines starting with "!" are Colab shell commands
        py = "\n".join("#" + ln if ln.lstrip().startswith("!") else ln for ln in c.splitlines())
        compile(py, f"cell{i}", "exec")

    ns: dict = {}
    exec(code[1], ns)
    ns["CORPUS_DIR"] = str(CORPUS_DIR)
    exec(code[2], ns)

    for version in ("full", "normalized"):
        local = load_corpus(version)
        same_text = (local["text"].to_numpy() == ns["data"][version]["text"].to_numpy()).all()
        print(f"{version}: texts equal to local: {same_text}")
    local_folds = assign_folds(load_corpus("full")["pair_id"])
    print(f"folds equal to local: {(local_folds == ns['folds']).all()}")


if __name__ == "__main__":
    main()
