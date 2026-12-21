"""The temporal priors report's tables, built from the results of the pattern and time-column studies.

Each table is written as the LaTeX rows of the report's ``tabular``; the header and caption stay in the
report. The numbers come from ``summaries.py``, the same functions the figures use:

* ``error_table``: RMSE over the oracle's (``excess``), median over the cells of each condition, with
  time (pattern study). Bold: the best of the row, unless every model ties.
* ``time_table``: RMSE without time over RMSE with time, the geometric mean over datasets with a 95%
  bootstrap interval (pattern study). Bold: the interval excludes 1.
* ``representation_table``: the same ratio per time column of the trend and seasonal series
  (time-column study).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from beyondarena_studies.studies.temporal_priors.summaries import (
    excess_summary,
    ratio_summary,
    versus_arm,
    with_design,
    with_representation,
)

MODELS = (
    "Seldon",
    "Seldon-Mini",
    "Kumo-Tabular",
    "Kumo-Tabular-Small",
    "TabICLv2",
    "XGBoost",
    "LightGBM",
    "Linear",
)
#: The error table also shows the training mean, the floor every model should beat.
ERROR_MODELS = (*MODELS, "TrainMean")
#: Rows of the pattern study's tables: condition and label.
CONDITION_ROWS = (
    ("const", "Constant"),
    ("trend", "Linear trend"),
    ("season", "Seasonality"),
    ("ar", "Autoregressive"),
    ("gp", "Gaussian process"),
    ("shift_train", "Shift, early in training"),
    ("shift_test_seen", "Shift, end of training"),
    ("shift_test_unseen", "Shift, test rows only"),
)
#: Blocks of the time-column study's table: title, then (condition, label) rows.
REPRESENTATION_BLOCKS = (
    (
        "Seasonality, cycle of arbitrary length",
        (
            ("season@hour", "hourly dates"),
            ("season@day", "daily dates"),
            ("season@minute", "dates a minute apart"),
            ("season@index", "row index"),
            ("season@unix", "Unix time"),
        ),
    ),
    ("Seasonality, cycle of one day", (("season@aligned", "dates"),)),
    (
        "Linear trend (control)",
        (
            ("trend@hour", "hourly dates"),
            ("trend@day", "daily dates"),
            ("trend@minute", "dates a minute apart"),
            ("trend@index", "row index"),
            ("trend@unix", "Unix time"),
        ),
    ),
)


def _bold(text: str) -> str:
    return f"\\textbf{{{text}}}"


def error_table(results: pd.DataFrame, datasets: pd.DataFrame) -> str:
    """Rows of ``tab:temporal-priors-error``: median RMSE over the oracle's, with time, per condition."""
    medians = excess_summary(with_design(results, datasets)).pivot(index="condition", columns="model", values="median")
    lines = []
    for condition, label in CONDITION_ROWS:
        values = [f"{medians.at[condition, m]:.2f}" for m in ERROR_MODELS]
        best = min(values, key=float)
        tie = len(set(values)) == 1
        cells = [_bold(v) if v == best and not tie else v for v in values]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def _ratio_cells(summary: pd.DataFrame, condition: str) -> list[str]:
    rows = summary[summary.condition == condition].set_index("model")
    cells = []
    for model in MODELS:
        r = rows.loc[model]
        text = f"{r.ratio:.2f}"
        cells.append(_bold(text) if r.lo > 1 or r.hi < 1 else text)
    return cells


def time_ratios(results: pd.DataFrame, datasets: pd.DataFrame, *, by_representation: bool = False) -> pd.DataFrame:
    """RMSE without time over RMSE with time, per condition and model, with its bootstrap interval."""
    design = with_design(results, datasets)
    if by_representation:
        design = with_representation(design)
    return ratio_summary(versus_arm(design, "no_both", "base"))


def time_table(results: pd.DataFrame, datasets: pd.DataFrame) -> str:
    """Rows of ``tab:temporal-priors-time``: the effect of removing time, per condition (pattern study)."""
    summary = time_ratios(results, datasets)
    return "\n".join(f"{label} & " + " & ".join(_ratio_cells(summary, c)) + " \\\\" for c, label in CONDITION_ROWS)


def representation_table(results: pd.DataFrame, datasets: pd.DataFrame) -> str:
    """Rows of ``tab:temporal-representation``: the effect of removing time, per time column (time-column study)."""
    summary = time_ratios(results, datasets, by_representation=True)
    lines = []
    for title, rows in REPRESENTATION_BLOCKS:
        lines.append(f"\\multicolumn{{{len(MODELS) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\")
        lines += [f"\\quad {label} & " + " & ".join(_ratio_cells(summary, c)) + " \\\\" for c, label in rows]
    return "\n".join(lines)


def compare_results(built: pd.DataFrame, expected: pd.DataFrame, rtol: float = 0.0) -> pd.DataFrame:
    """The cells of ``results.csv`` whose error differs from ``expected`` by more than ``rtol``, or that only
    one side has."""
    key = ["model", "dataset", "arm", "split", "seed"]
    merged = built[[*key, "metric_error"]].merge(
        expected[[*key, "metric_error"]], on=key, how="outer", suffixes=("", "_expected"), indicator=True
    )
    off = (merged.metric_error - merged.metric_error_expected).abs() > rtol * merged.metric_error_expected.abs()
    return merged[(merged._merge != "both") | off].drop(columns="_merge").reset_index(drop=True)


def write_tables(patterns: Path, time_columns: Path, out_dir: Path) -> list[Path]:
    """Write the three tables' rows from the ``results.csv`` and ``datasets.csv`` of each study's output
    directory, and return their paths."""
    a = [pd.read_csv(patterns / f"{name}.csv") for name in ("results", "datasets")]
    b = [pd.read_csv(time_columns / f"{name}.csv") for name in ("results", "datasets")]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "tab_error.tex": error_table(*a),
        "tab_time.tex": time_table(*a),
        "tab_representation.tex": representation_table(*b),
    }
    paths = []
    for name, content in outputs.items():
        path = out_dir / name
        path.write_text(content + "\n", encoding="utf-8")
        paths.append(path)
    return paths
