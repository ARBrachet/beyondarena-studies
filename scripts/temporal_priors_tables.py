"""Build the temporal priors report's tables from the results of the pattern and time-column studies.

Reads ``results.csv`` and ``datasets.csv`` of each study's output directory (written by ``report``) and
writes to ``--out`` the LaTeX rows of the report's three tables: ``tab_error.tex`` (error over the noise
level, pattern study), ``tab_time.tex`` (effect of removing time, pattern study) and
``tab_representation.tex`` (effect of removing time per time column, time-column study). With
``--expected``, it also compares each study's ``results.csv`` with the reference run and exits with an
error when a cell differs.

Usage, from the repository root, after ``report`` on patterns.toml and time_columns.toml::

    python -P scripts/temporal_priors_tables.py --expected docs/temporal_priors_reference --rtol 0.01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from beyondarena_studies.studies.temporal_priors.tables import compare_results, write_tables

OUTPUTS = Path("outputs/temporal_priors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patterns", type=Path, default=OUTPUTS / "patterns", help="output_dir of patterns.toml")
    parser.add_argument(
        "--time-columns", type=Path, default=OUTPUTS / "time_columns", help="output_dir of time_columns.toml"
    )
    parser.add_argument("--out", type=Path, default=OUTPUTS / "tables", help="where to write the tables")
    parser.add_argument("--expected", type=Path, help="folder of the reference run: patterns/ and time_columns/")
    parser.add_argument("--rtol", type=float, default=0.0, help="relative tolerance of the comparison")
    args = parser.parse_args()

    for path in write_tables(args.patterns, args.time_columns, args.out):
        print(path)
    if args.expected:
        for name, run in (("patterns", args.patterns), ("time_columns", args.time_columns)):
            reference = args.expected / name / "results.csv"
            off = compare_results(pd.read_csv(run / "results.csv"), pd.read_csv(reference), args.rtol)
            if len(off):
                raise SystemExit(f"{len(off)} cells of {name} differ from {reference}:\n{off.to_string()}")
            print(f"every cell of {name} equals {reference} (rtol {args.rtol})")


if __name__ == "__main__":
    main()
