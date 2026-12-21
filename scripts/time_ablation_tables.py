"""Build the time-ablation report's tables from the results of study.toml and its two random controls.

Reads ``results.csv`` of each configuration's output directory (written by ``report``), and writes to
``--out``: ``cells.csv`` (every result the tables read) and the LaTeX rows of the report's four tables,
``tab_delta.tex``, ``tab_key.tex``, ``tab_random.tex`` and ``tab_raw.tex``. With ``--expected``, it also
compares ``cells.csv`` with the reference values and exits with an error when a cell differs.

Usage, from the repository root, after ``report`` on the three configurations::

    python -P scripts/time_ablation_tables.py --expected docs/time_ablation_cells.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from beyondarena_studies.studies.time_ablation.tables import compare_cells, write_tables

OUTPUTS = Path("outputs/time_ablation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=OUTPUTS / "study", help="output_dir of study.toml")
    parser.add_argument("--random", type=Path, default=OUTPUTS / "random_control", help="random_control.toml's")
    parser.add_argument(
        "--nontime", type=Path, default=OUTPUTS / "random_nontime_control", help="random_nontime_control.toml's"
    )
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tables", help="where to write the tables")
    parser.add_argument("--expected", type=Path, help="reference cells.csv to compare with")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance of the comparison")
    args = parser.parse_args()

    results = [pd.read_csv(d / "results.csv") for d in (args.study, args.random, args.nontime)]
    for path in write_tables(*results, args.out):
        print(path)
    if args.expected:
        off = compare_cells(pd.read_csv(args.out / "cells.csv"), pd.read_csv(args.expected), args.rtol)
        if len(off):
            raise SystemExit(f"{len(off)} cells differ from {args.expected}:\n{off.to_string()}")
        print(f"every cell equals {args.expected} (rtol {args.rtol})")


if __name__ == "__main__":
    main()
