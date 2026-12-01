"""Command line.

    python -m fakebr run e1 e2        # run selected experiments
    python -m fakebr run all          # run E1, E2, E3, E5, E6, E7, E8, E9, E10
    python -m fakebr compare results/predictions/full_LinearSVM.csv results/predictions/bertimbau_full.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd


def _run(names: list[str]) -> None:
    from .experiments import EXPERIMENTS

    if "all" in names:
        names = list(EXPERIMENTS)
    for n in names:
        t0 = time.perf_counter()
        EXPERIMENTS[n]()
        print(f"\n[{n}] finished in {time.perf_counter() - t0:.0f}s")


def _compare(files: list[str]) -> None:
    from .evaluation import metrics, pairwise_mcnemar

    preds, base = {}, None
    for f in files:
        d = pd.read_csv(f).sort_values(["pair_id", "label"]).reset_index(drop=True)
        if base is None:
            base = d[["pair_id", "label"]]
        elif not d[["pair_id", "label"]].equals(base):
            sys.exit(f"{f} does not have the same articles/order as {files[0]}")
        preds[Path(f).stem] = d["pred"].to_numpy()

    y = base["label"].to_numpy()
    print(pd.DataFrame({k: metrics(y, p) for k, p in preds.items()}).T.to_string(float_format="%.4f"))
    print("\nMcNemar:\n" + pairwise_mcnemar(y, preds).to_string(index=False))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m fakebr")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run experiments")
    r.add_argument("experiments", nargs="+", choices=["e1", "e2", "e3", "e5", "e6", "e7", "e8", "e9", "e10", "all"])
    c = sub.add_parser("compare", help="compare prediction files (McNemar)")
    c.add_argument("files", nargs="+")
    args = p.parse_args()
    if args.cmd == "run":
        _run(args.experiments)
    else:
        _compare(args.files)


if __name__ == "__main__":
    main()
