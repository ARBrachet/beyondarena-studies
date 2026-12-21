"""The time-ablation report's tables, built from the results of its three configurations.

``study.toml`` gives every model's test error per dataset, arm and split. ``random_control.toml`` and
``random_nontime_control.toml`` give the random removals, each compared with the base arm of its own run.
A table is written as the LaTeX rows of the report's ``tabular``; the header and caption stay in the report.

Every change is the mean error of an arm over the splits (and, for a random arm, over its draws), relative to
the mean error of ``base`` over the same splits, in percent: negative means the removal lowered the error.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from beyondarena_studies.config import BENCHMARK_SEED
from beyondarena_studies.util import short_name

MODELS = ("Seldon", "Seldon-Mini", "Kumo-Tabular", "Kumo-Tabular-Small", "TabICLv2", "XGBoost", "LightGBM")
TREES = ("XGBoost", "LightGBM")
#: The outer splits of every cell; a change is computed only where all of them have a result.
SPLITS = ("r0f0", "r1f0", "r2f0")
#: Draws of each random arm (``random_<arm>_<draw>``).
N_DRAWS = 3

HOTEL = "hotel_booking_demand"
SBERBANK = "sberbank_housing_market_forecasting"
MERCEDES = "mercedes_benz_greener_manufacturing"
#: Dataset short names in the report's order, with their label.
LABELS = {
    MERCEDES: "mercedes\\_benz",
    SBERBANK: "sberbank",
    HOTEL: "hotel\\_booking",
    "coffee_rating_prediction": "coffee\\_rating",
    "kick": "kick",
    "garments_worker_productivity": "garments",
    "ghanas_indigenous_intel": "ghanas",
    "california_house_prices_2020": "california\\_house",
    "anes_voting_2026": "anes\\_voting",
}
METRIC_LABELS = {"rmse": "RMSE", "roc_auc": "$1-$AUC", "log_loss": "log loss"}

#: Rows of the change table: a block title, then (dataset, arm) rows.
DELTA_BLOCKS = (
    ("\\arm{no\\_time}", ((HOTEL, "no_time"), (SBERBANK, "no_time"), ("kick", "no_time"))),
    (
        "\\arm{no\\_both}, datasets where Seldon ranks low",
        ((MERCEDES, "no_both"), (SBERBANK, "no_both"), (HOTEL, "no_both")),
    ),
    ("\\arm{no\\_both}, controls", (("coffee_rating_prediction", "no_both"), ("kick", "no_both"))),
    (
        "\\arm{no\\_both}, other temporal datasets",
        tuple(
            (d, "no_both")
            for d in (
                "garments_worker_productivity",
                "ghanas_indigenous_intel",
                "california_house_prices_2020",
                "anes_voting_2026",
            )
        ),
    ),
)
#: The test-error table: dataset, arms, number format.
KEY_ROWS = (
    (HOTEL, ("base", "no_both", "no_time"), "{:.3f}"),
    (SBERBANK, ("base", "no_both", "no_time"), "{:.3f}"),
    (MERCEDES, ("base", "no_both"), "{:.2f}"),
)
#: The random-removal table: the time arm a random arm matches, per dataset.
RANDOM_ROWS = ((HOTEL, "no_time"), (SBERBANK, "no_time"), (SBERBANK, "no_both"), (MERCEDES, "no_both"))


def cells(results: pd.DataFrame) -> pd.DataFrame:
    """The benchmark-seed results of the report's models, one row per model, dataset, arm and split.

    ``dataset`` becomes the short name (``kick``). Raises when a cell has more than one result, which
    happens when results of two runs were copied into one output directory.
    """
    df = results[(results.seed == BENCHMARK_SEED) & results.model.isin(MODELS)].copy()
    df["dataset"] = df.dataset.map(short_name)
    duplicated = df.duplicated(["model", "dataset", "arm", "split"], keep=False)
    if duplicated.any():
        raise ValueError(f"more than one result per cell:\n{df[duplicated].to_string()}")
    return df.reset_index(drop=True)


def _errors(table: pd.DataFrame, dataset: str, model: str) -> pd.DataFrame:
    return table[(table.dataset == dataset) & (table.model == model)]


def _base(rows: pd.DataFrame) -> pd.Series | None:
    base = rows[rows.arm == "base"].set_index("split").metric_error
    return base if set(base.index) == set(SPLITS) else None


def change(table: pd.DataFrame, dataset: str, arm: str, model: str) -> float | None:
    """Change in mean test error of ``arm`` vs ``base`` over the splits, in percent; None if a split is missing."""
    rows = _errors(table, dataset, model)
    base = _base(rows)
    other = rows[rows.arm == arm].set_index("split").metric_error
    if base is None or set(other.index) != set(SPLITS):
        return None
    return 100 * (other.mean() / base.mean() - 1)


def random_change(table: pd.DataFrame, dataset: str, matched: str, model: str, *, non_time: bool) -> float | None:
    """Change in mean test error of the random arms matched to ``matched`` vs ``base``, over draws and splits.

    ``non_time`` selects the draws from the non-time columns (``random_nontime_<arm>_<draw>``) instead of
    the draws from every column (``random_<arm>_<draw>``). None if a draw or a split is missing.
    """
    rows = _errors(table, dataset, model)
    base = _base(rows)
    arms = {f"random_{'nontime_' if non_time else ''}{matched}_{draw}" for draw in range(N_DRAWS)}
    drawn = rows[rows.arm.isin(arms)]
    found = set(zip(drawn.arm, drawn.split, strict=True))
    if base is None or found != {(a, s) for a in arms for s in SPLITS}:
        return None
    return 100 * (drawn.metric_error.mean() / base.mean() - 1)


def shade(value: float | None) -> str:
    """A change in percent as the report's cell: rounded to a whole percent, shaded by its size."""
    if value is None:
        return "--"
    r = int(np.round(value))
    text = f"${'+' if r > 0 else '-' if r < 0 else ''}{abs(r)}\\%$"
    if r <= -10:
        macro = "nkGainS"
    elif r <= -3:
        macro = "nkGainL"
    elif r < 3:
        macro = "nkNoise"
    elif r < 10:
        macro = "nkLoss"
    else:
        macro = "nkLossS"
    return f"\\{macro}{{{text}}}"


def _arm(arm: str) -> str:
    return "\\arm{" + arm.replace("_", "\\_") + "}"


def delta_table(study: pd.DataFrame) -> str:
    """The rows of Table ``tab:delta``: change of every model per dataset and time arm."""
    lines = []
    for i, (title, rows) in enumerate(DELTA_BLOCKS):
        if i:
            lines.append("\\midrule" if i == 1 else "\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{8}}{{l}}{{{title}}} \\\\")
        for dataset, arm in rows:
            values = " & ".join(shade(change(study, dataset, arm, m)) for m in MODELS)
            lines.append(f"\\quad\\ds{{{LABELS[dataset]}}} & {values} \\\\")
    return "\n".join(lines)


def _mean_errors(study: pd.DataFrame, dataset: str, arm: str) -> pd.Series:
    rows = study[(study.dataset == dataset) & (study.arm == arm)]
    complete = rows.groupby("model").split.apply(set).map(lambda s: s == set(SPLITS))
    means = rows.groupby("model").metric_error.mean()
    missing = [m for m in MODELS if not complete.get(m, False)]
    if missing:
        raise ValueError(f"{dataset} {arm}: no result on every split for {', '.join(missing)}")
    return means


def key_table(study: pd.DataFrame) -> str:
    """The rows of Table ``tab:key``: mean test error, best in bold, and Seldon's gap to the best tree."""
    lines = []
    for dataset, arms, fmt in KEY_ROWS:
        if lines:
            lines.append("\\midrule")
        metric = METRIC_LABELS[study[study.dataset == dataset].metric.iloc[0]]
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\ds{{{LABELS[dataset]}}}, test error {metric}}} \\\\")
        for arm in arms:
            means = _mean_errors(study, dataset, arm)
            best_tree = min(means[m] for m in TREES)
            best = min(MODELS, key=lambda m: means[m])

            def error(model: str, means=means, best=best, fmt=fmt) -> str:
                text = fmt.format(means[model])
                return f"\\textbf{{{text}}}" if model == best else text

            def gap(model: str, means=means, best_tree=best_tree) -> str:
                value = 100 * (means[model] / best_tree - 1)
                return f"\\{'nkWin' if value < 0 else 'nkGap'}{{${value:+.1f}$}}"

            values = [error("Seldon"), gap("Seldon"), error("Seldon-Mini"), gap("Seldon-Mini")]
            values += [error(m) for m in MODELS[2:]]
            lines.append(f"\\quad{_arm(arm)} & " + " & ".join(values) + " \\\\")
    return "\n".join(lines)


def removed_columns(study: pd.DataFrame, dataset: str, arm: str) -> list[tuple[int, int]]:
    """Per split, the columns ``arm`` removes and the columns of ``base``, from the single fits' tables.

    The single-fit models read the same table, so they record the same ``n_features``; raises otherwise.
    """
    rows = study[(study.dataset == dataset) & study.n_features.notna()]
    counts = rows.groupby(["arm", "split"]).n_features.agg(["min", "max"])
    if (counts["min"] != counts["max"]).any():
        raise ValueError(f"{dataset}: the single fits of one cell read tables of different widths")
    n = counts["min"].astype(int)
    return [(n[("base", s)] - n[(arm, s)], n[("base", s)]) for s in SPLITS]


def columns_phrase(pairs: list[tuple[int, int]]) -> str:
    """``(20, 45)`` on every split reads ``20 of 45 columns``; see the tests for the other forms."""
    removed = {r for r, _ in pairs}
    totals = sorted({t for _, t in pairs})
    if len(removed) == 1:
        total = str(totals[0]) if len(totals) == 1 else f"{totals[0]}--{totals[-1]}"
        return f"{removed.pop()} of {total} columns"
    counted = Counter(pairs).most_common()
    (r, t), _ = counted[0]
    words = {1: "one split", 2: "two splits"}
    rest = "; ".join(f"{r2} of {t2} on {words.get(k, f'{k} splits')}" for (r2, t2), k in counted[1:])
    return f"{r} of {t} columns; {rest}"


def random_table(study: pd.DataFrame, random: pd.DataFrame, nontime: pd.DataFrame) -> str:
    """The rows of Table ``tab:random``: removing the time columns vs as many columns drawn at random.

    ``random`` holds the draws from every column (``random_control.toml``), ``nontime`` the draws from the
    non-time columns (``random_nontime_control.toml``); each is compared with the base arm of its own run.
    """
    lines = []
    for dataset, arm in RANDOM_ROWS:
        if lines:
            lines.append("\\midrule")
        phrase = columns_phrase(removed_columns(study, dataset, arm))
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\ds{{{LABELS[dataset]}}}, {_arm(arm)} ({phrase})}} \\\\")
        lines.append("\\quad time & " + " & ".join(shade(change(study, dataset, arm, m)) for m in MODELS) + " \\\\")
        drawn = [shade(random_change(random, dataset, arm, m, non_time=False)) for m in MODELS]
        lines.append("\\quad random & " + " & ".join(drawn) + " \\\\")
        if dataset in set(nontime.dataset):
            values = [random_change(nontime, dataset, arm, m, non_time=True) for m in MODELS]
            cells_ = ["" if v is None else shade(v) for v in values]
            lines.append("\\quad random, non-time & " + " & ".join(cells_) + " \\\\")
    return "\n".join(lines)


def raw_table(study: pd.DataFrame) -> str:
    """The rows of the appendix table: mean test error over the splits, per dataset, arm and model."""
    lines = []
    for dataset, label in LABELS.items():
        rows = study[study.dataset == dataset]
        if rows.empty:
            continue
        if lines:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\ds{{{label}}}, {METRIC_LABELS[rows.metric.iloc[0]]}}} \\\\")
        fmt = "{:.3f}" if dataset == MERCEDES else "{:.4f}"
        for arm in ("base", "no_both", "no_time"):
            if arm not in set(rows.arm):
                continue
            means = _mean_errors(study, dataset, arm)
            best = min(means[m] for m in MODELS)
            values = [
                f"\\textbf{{{fmt.format(means[m])}}}" if means[m] == best else fmt.format(means[m]) for m in MODELS
            ]
            lines.append(f"\\quad{_arm(arm)} & " + " & ".join(values) + " \\\\")
    return "\n".join(lines)


def all_cells(study: pd.DataFrame, random: pd.DataFrame, nontime: pd.DataFrame) -> pd.DataFrame:
    """Every result the tables read, tagged with the configuration it comes from."""
    columns = ["source", "model", "dataset", "arm", "split", "protocol", "metric", "metric_error", "provenance"]
    frames = []
    for source, table in (("study", study), ("random_control", random), ("random_nontime_control", nontime)):
        frame = table.assign(source=source)
        if "provenance" not in frame:
            frame["provenance"] = None
        frames.append(frame[columns])
    return pd.concat(frames, ignore_index=True).sort_values(columns[:5]).reset_index(drop=True)


def compare_cells(built: pd.DataFrame, expected: pd.DataFrame, rtol: float = 0.0) -> pd.DataFrame:
    """The cells whose error differs from ``expected`` by more than ``rtol``, or that only one side has."""
    key = ["source", "model", "dataset", "arm", "split"]
    merged = built[[*key, "metric_error"]].merge(
        expected[[*key, "metric_error"]], on=key, how="outer", suffixes=("", "_expected"), indicator=True
    )
    off = (merged.metric_error - merged.metric_error_expected).abs() > rtol * merged.metric_error_expected.abs()
    return merged[(merged._merge != "both") | off].drop(columns="_merge").reset_index(drop=True)


def write_tables(study: pd.DataFrame, random: pd.DataFrame, nontime: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write ``cells.csv`` and the four tables' rows (``tab_*.tex``) to ``out_dir``; return the paths."""
    study, random, nontime = cells(study), cells(random), cells(nontime)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cells.csv": all_cells(study, random, nontime),
        "tab_delta.tex": delta_table(study),
        "tab_key.tex": key_table(study),
        "tab_random.tex": random_table(study, random, nontime),
        "tab_raw.tex": raw_table(study),
    }
    paths = []
    for name, content in outputs.items():
        path = out_dir / name
        if isinstance(content, pd.DataFrame):
            content.to_csv(path, index=False)
        else:
            path.write_text(content + "\n", encoding="utf-8")
        paths.append(path)
    return paths
