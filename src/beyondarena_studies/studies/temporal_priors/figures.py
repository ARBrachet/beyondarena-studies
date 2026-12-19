"""The figures of the temporal priors study, written by ``beyondarena-studies figures``.

* ``priors.png``: one realization of each prior (the tiny r0 dataset): the observed target, its clean signal,
  and the three test windows.
* ``excess_error.png``: each model's RMSE over the oracle's (the error of a model that knows the clean
  target, so 1 is the noise floor), per condition, on the base arm.
* ``vs_seldon.png``: each model's RMSE relative to Seldon's on the same cell, per condition, on the base arm.
* ``time_effect.png``: each model's RMSE without the time column (``no_both``) relative to the base arm.

When the results hold several time axes (Experiment B: the same series under other time columns), the four
figures above use the hourly axis only, and three more have one panel per prior and time axis:
``representation_excess.png``, ``representation_time_effect.png`` and ``representation_vs_seldon.png``.

The panels are the conditions of ``summaries.py``, which computes every number drawn here.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from beyondarena_studies.studies.temporal_priors.summaries import (
    AXES,
    CONDITIONS,
    PRIORS,
    REPRESENTED,
    excess_summary,
    ratio_summary,
    versus_arm,
    versus_model,
    with_design,
    with_representation,
)

#: Model groups, each with one color (the first three slots of a palette whose slots were checked for
#: color-vision deficiency, pairwise). The names on the axis say which model a mark is; color the group.
GROUPS = {
    "In-context models (one fit)": (
        "#257de0",
        ("Seldon", "Seldon-Mini", "Kumo-Tabular", "Kumo-Tabular-Small", "TabICLv2", "RealMLP"),
    ),
    "Trees (bagged)": ("#f47230", ("XGBoost", "LightGBM")),
    "Baselines": ("#00b894", ("Linear", "TrainMean")),
}
MODEL_ORDER = [m for _, (_, models) in GROUPS.items() for m in models]
MODEL_COLOR = {m: color for _, (color, models) in GROUPS.items() for m in models}

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
NEUTRAL = "#9c9c9c"


# --- panels ---------------------------------------------------------------------------------------


def representation_panels(results: pd.DataFrame) -> tuple[dict[str, str], list[list[str]]]:
    """The labels and the layout of the representation figures: three panels a row, each prior on rows of
    its own, so a column holds the same kind of axis."""
    present = set(results.condition)
    labels, layout = {}, []
    for prior in REPRESENTED:
        keys = [f"{prior}@{axis}" for axis in AXES if f"{prior}@{axis}" in present]
        labels.update({key: f"{PRIORS[prior]}: {AXES[key.split('@')[1]]}" for key in keys})
        layout += [keys[i : i + 3] for i in range(0, len(keys), 3)]
    return labels, layout


# --- figures --------------------------------------------------------------------------------------


def _style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 9.5,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelcolor": TEXT_2,
            "ytick.labelcolor": TEXT,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 200,
        }
    )


def _models(frame: pd.DataFrame) -> list[str]:
    present = set(frame.model)
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


def _group_legend(fig, models: list[str], top: float) -> None:
    """The model groups, on one line whose top is at figure fraction ``top``, from the left edge."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6, color=color, label=label)
        for label, (color, group) in GROUPS.items()
        if any(m in models for m in group)
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, top),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        labelcolor=TEXT,
        handletextpad=0.3,
        columnspacing=1.2,
    )


def _interval_panels(
    summary: pd.DataFrame,
    value: str,
    lo: str,
    hi: str,
    title: str,
    note: str,
    xlabel: str,
    reference: float | None,
    labels: dict[str, str] = CONDITIONS,
    layout: list[list[str]] | None = None,
):
    """One panel per condition, models on the y axis: a dot at ``value`` and a line from ``lo`` to ``hi``,
    on a log x axis shared by the panels. ``labels`` names the panels and orders them four a row, unless
    ``layout`` gives the rows. The figure is 8.5 inches wide, so it stays readable at the width of a page."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    models = _models(summary)
    if layout is None:
        present = set(summary.condition)
        keys = [c for c in labels if c in present]
        layout = [keys[i : i + 4] for i in range(0, len(keys), 4)]
    nrows, ncols = len(layout), max(len(row) for row in layout)
    fig, grid = plt.subplots(
        nrows, ncols, figsize=(8.5, (0.2 * len(models) + 0.75) * nrows + 1.15), sharey=True, sharex=True, squeeze=False
    )
    axes, conditions = [], []
    for i, row in enumerate(layout):
        for j in range(ncols):
            if j < len(row):
                axes.append(grid[i, j])
                conditions.append(row[j])
            else:
                grid[i, j].axis("off")
    y = {m: i for i, m in enumerate(models)}
    lows, highs = summary[lo].min(), summary[hi].max()
    if reference is not None:
        lows, highs = min(lows, reference), max(highs, reference)
    for ax, condition in zip(axes, conditions, strict=True):
        part = summary[summary.condition == condition]
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        if reference is not None:
            ax.axvline(reference, color=NEUTRAL, linewidth=1, zorder=1)
        for row in part.itertuples():
            color = MODEL_COLOR.get(row.model, NEUTRAL)
            yy = y[row.model]
            ax.plot([getattr(row, lo), getattr(row, hi)], [yy, yy], color=color, linewidth=1.8, solid_capstyle="round")
            ax.plot(
                getattr(row, value),
                yy,
                "o",
                markersize=5,
                color=color,
                markeredgecolor=SURFACE,
                markeredgewidth=1.2,
                zorder=3,
            )
        ax.set_title(labels[condition], fontsize=9)
        ax.set_xscale("log")
        ax.tick_params(axis="x", labelbottom=True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), models)
    for ax in grid[:, 0]:
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    pad = (highs / lows) ** 0.06
    axes[0].set_xlim(lows / pad, highs * pad)
    ticks = _log_ticks(lows / pad, highs * pad)
    for ax in axes:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
    fig.supxlabel(xlabel, color=TEXT_2, fontsize=9)
    height = fig.get_figheight()
    # fig.text rather than suptitle: tight_layout would reserve the title's room a second time.
    fig.text(0.01, 1 - 0.1 / height, title, ha="left", va="top", color=TEXT, fontsize=10.5, fontweight="bold")
    fig.text(0.01, 1 - 0.36 / height, textwrap.fill(note, 135), ha="left", va="top", color=TEXT_2, fontsize=8)
    # Title, note, then the legend on a line of its own, so a long title never runs into it.
    _group_legend(fig, models, top=1 - 0.68 / height)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.98 / height))
    return fig


def _log_ticks(lo: float, hi: float) -> list[float]:
    """Round ratios between ``lo`` and ``hi``, spaced for a log axis: finer when the range is narrow."""
    span = hi / lo
    if span > 4:
        candidates = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    elif span > 1.8:
        candidates = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3]
    else:
        candidates = [0.8, 0.9, 1, 1.1, 1.25]
    return [v for v in candidates if lo <= v <= hi]


def plot_excess(results: pd.DataFrame, path: Path, arm: str = "base", **panels) -> Path:
    """``panels``: the ``labels`` and ``layout`` of ``_interval_panels``, and ``per``, the title's name for a
    panel."""
    per = panels.pop("per", "condition")
    s = excess_summary(results, arm)
    fig = _interval_panels(
        s,
        "median",
        "q25",
        "q75",
        title=f"Error over the noise floor, per {per} ({arm} arm)",
        note="RMSE / oracle RMSE (the oracle knows the clean target; 1 is the floor). "
        "Dot: median over the condition's cells (datasets × splits); line: interquartile range.",
        xlabel="RMSE / oracle RMSE (log scale)",
        reference=1.0,
        **panels,
    )
    fig.savefig(path)
    return path


def plot_vs_model(results: pd.DataFrame, path: Path, reference: str = "Seldon", arm: str = "base", **panels) -> Path:
    per = panels.pop("per", "condition")
    s = ratio_summary(versus_model(results, reference, arm))
    fig = _interval_panels(
        s,
        "ratio",
        "lo",
        "hi",
        title=f"RMSE relative to {reference}, per {per} ({arm} arm)",
        note=f"Right of 1: worse than {reference} on the same cells. Dot: geometric mean over "
        f"{int(s.n_datasets.max())} datasets of each dataset's mean log ratio over its splits; "
        "line: 95% bootstrap interval over datasets.",
        xlabel=f"RMSE / {reference} RMSE (log scale)",
        reference=1.0,
        **panels,
    )
    fig.savefig(path)
    return path


def plot_arm_effect(results: pd.DataFrame, path: Path, arm: str = "no_both", base: str = "base", **panels) -> Path:
    per = panels.pop("per", "condition")
    s = ratio_summary(versus_arm(results, arm, base))
    fig = _interval_panels(
        s,
        "ratio",
        "lo",
        "hi",
        title=f"Effect of removing the time column, per {per}",
        note=f"RMSE on {arm} (covariates only) / RMSE on {base} (with the encoded time column), same model and "
        "cell. Right of 1: time helped. Dot: geometric mean over datasets; line: 95% bootstrap interval.",
        xlabel=f"RMSE {arm} / RMSE {base} (log scale)",
        reference=1.0,
        **panels,
    )
    fig.savefig(path)
    return path


def plot_examples(examples: dict[str, tuple[pd.DataFrame, dict]], path: Path) -> Path:
    """One panel per prior: ``examples[prior]`` is a dataset's truth frame and its generation record."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    priors = [p for p in PRIORS if p in examples]
    ncols = 2
    nrows = -(-len(priors) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, 1.7 * nrows + 0.6), squeeze=False)
    for ax, prior in zip(axes.flat, priors, strict=False):
        frame, record = examples[prior]
        # The time column of the study's axes: ``date`` (datetime axes) or ``time_index`` (numeric ones).
        t = pd.to_datetime(frame["date"]) if "date" in frame else frame["time_index"]
        for split in record["splits"]:
            start, stop = split["test_start"], split["test_stop"] - 1
            ax.axvspan(t.iloc[start], t.iloc[stop], color="#efefef", linewidth=0, zorder=0)
            ax.text(
                t.iloc[start],
                1.0,
                split["split"][:2],
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="bottom",
                color=TEXT_2,
                fontsize=7.5,
            )
        ax.plot(t, frame["y"], "o", markersize=1.5, color=NEUTRAL, markeredgewidth=0, zorder=2)
        ax.plot(t, frame["y_clean"], color="#257de0", linewidth=1.2, zorder=3)
        cp = record.get("change_point")
        if cp is not None:
            ax.axvline(_grid_time(cp, frame, t), color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
        s = record["summary"]
        ax.set_title(f"{PRIORS[prior]}  ({s['n_kept']} of {s['n_grid']:,} hourly points kept)", pad=10, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelcolor=TEXT_2)
        if np.issubdtype(np.asarray(t).dtype, np.datetime64):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    for ax in list(axes.flat)[len(priors) :]:
        ax.axis("off")
    if len(priors) % ncols:
        _examples_key(list(axes.flat)[len(priors)])
    fig.suptitle(
        "One realization of each prior (tiny size, realization 0): target y",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    return path


def _grid_time(grid_index: int, frame: pd.DataFrame, t: pd.Series):
    """The time of grid point ``grid_index``: the kept row at or after it (the plot shows kept rows only)."""
    pos = int(np.searchsorted(frame["grid_index"].to_numpy(), grid_index))
    return t.iloc[min(pos, len(t) - 1)]


def _examples_key(ax) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=4, color=NEUTRAL, label="observed y (kept rows)"),
        Line2D([], [], color="#257de0", linewidth=1.5, label="clean signal of y"),
        Patch(color="#efefef", label="test windows r0 (newest), r1, r2;\ntraining = all earlier rows"),
        Line2D([], [], color=TEXT_2, linewidth=0.8, linestyle=(0, (3, 2)), label="change point (level shifts)"),
    ]
    ax.legend(handles=handles, loc="center left", frameon=False, labelcolor=TEXT, fontsize=8)


def load_examples(truth_dir: Path, datasets: list[str], size: str = "tiny", realization: int = 0) -> dict:
    """``{prior: (truth frame, record)}`` for the first dataset of each prior at ``size`` and ``realization``."""
    examples = {}
    for name in datasets:
        record_path = truth_dir / f"{name}.json"
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text())
        s = record["summary"]
        if s["size"] != size or int(s["realization"]) != realization or s["prior"] in examples:
            continue
        if s.get("time_axis", "hour") != "hour":
            continue
        examples[s["prior"]] = (pd.read_parquet(truth_dir / f"{name}.parquet"), record)
    return examples


def write_figures(results: pd.DataFrame, datasets: pd.DataFrame, truth_dir: Path | None, out: Path) -> list[Path]:
    """Write every figure the results allow into ``out`` and return their paths."""
    _style()
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    results = with_design(results, datasets)
    paths = []
    if truth_dir is not None:
        examples = load_examples(truth_dir, list(datasets.dataset))
        if examples:
            paths.append(plot_examples(examples, out / "priors.png"))
    several_axes = results.time_axis.nunique() > 1
    figure_sets = [(results[results.time_axis == "hour"] if several_axes else results, "", {})]
    if several_axes:
        represented = with_representation(results)
        labels, layout = representation_panels(represented)
        panels = {"labels": labels, "layout": layout, "per": "prior and time column"}
        figure_sets.append((represented, "representation_", panels))
    for frame, prefix, panels in figure_sets:
        if frame.empty:
            continue
        arms, models = set(frame.arm), set(frame.model)
        if "base" in arms:
            paths.append(plot_excess(frame, out / f"{prefix}excess_error.png", **panels))
            if "Seldon" in models:
                paths.append(plot_vs_model(frame, out / f"{prefix}vs_seldon.png", **panels))
        if {"base", "no_both"} <= arms:
            paths.append(plot_arm_effect(frame, out / f"{prefix}time_effect.png", **panels))
    plt.close("all")
    return paths
