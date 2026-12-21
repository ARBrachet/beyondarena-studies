"""The temporal priors study's results, as the tables its figures and reports read.

* ``with_design`` adds to ``results.csv`` each cell's prior, time axis, size, condition, and ``excess``: its
  RMSE over the oracle's, the RMSE of a model that knows the clean target (the noise level of the test
  window, so 1 is the floor).
* ``excess_summary``: the median and quartiles of ``excess`` per condition and model.
* ``versus_model`` and ``versus_arm``: per-cell log ratios of RMSE, against a reference model on the same
  cell, or against the base arm of the same model and cell.
* ``ratio_summary``: a ratio per condition and model, with its bootstrap interval.

A condition is a prior family, except that the level shift placed in the test windows is two conditions.
Its change point lies in the oldest test window (r2), so only split r2f0 tests a shift the training rows
never show; on r1f0 and r0f0 the shift is in the last training rows. ``with_representation`` keys the
conditions of the time-column study by prior and time axis instead (``trend@index``).

A ratio is the geometric mean over datasets of the mean log ratio of each dataset's cells (its splits).
Its interval is a 95% percentile bootstrap that resamples the datasets of the condition, so the splits of
one dataset, which share their series, move together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Prior families in the order the figures show them, with their labels.
PRIORS = {
    "const": "Constant",
    "trend": "Linear trend",
    "season": "Seasonality",
    "ar": "Autoregressive",
    "gp": "Gaussian process",
    "shift_train": "Level shift, early in training",
    "shift_test": "Level shift, in the oldest test window",
}
#: The panels of the result figures: the priors, with the shift of the test windows split by whether the
#: split's training rows include the shift.
CONDITIONS = {
    "const": "Constant",
    "trend": "Linear trend",
    "season": "Seasonality",
    "ar": "Autoregressive",
    "gp": "Gaussian process",
    "shift_train": "Shift early in training",
    "shift_test_seen": "Shift late in training",
    "shift_test_unseen": "Shift in test only",
}
#: The time columns of the study's axes (``design.TIME_AXES``), in the order the figures show them.
AXES = {
    "hour": "hourly dates",
    "day": "daily dates",
    "minute": "dates a minute apart",
    "aligned": "dates, period = 1 day",
    "index": "row index",
    "unix": "Unix time",
}
#: The priors the time-column study shows under several time axes.
REPRESENTED = ("trend", "season")


def with_design(results: pd.DataFrame, datasets: pd.DataFrame) -> pd.DataFrame:
    """``results`` with each row's prior, condition, size and oracle RMSE (from ``datasets.csv``) and
    ``excess``, its error over the oracle's."""
    d = datasets.set_index("dataset")
    out = results.copy()
    out["prior"] = out.dataset.map(d["prior"])
    out["time_axis"] = out.dataset.map(d["time_axis"]) if "time_axis" in d else "hour"
    out["size"] = out.dataset.map(d["size"])
    cells = list(zip(out.dataset, out.split, strict=True))
    out["oracle"] = [d.at[ds, f"{split}_oracle_rmse"] for ds, split in cells]
    out["excess"] = out.metric_error / out.oracle
    seen = [d.get(f"{split}_post_shift_train_rows", pd.Series(dtype=float)).get(ds, np.nan) for ds, split in cells]
    out["condition"] = np.where(
        out.prior == "shift_test",
        np.where(np.asarray(seen, dtype=float) > 0, "shift_test_seen", "shift_test_unseen"),
        out.prior,
    )
    return out


def with_representation(results: pd.DataFrame) -> pd.DataFrame:
    """The rows of the ``REPRESENTED`` priors, each with ``condition`` set to ``<prior>@<time axis>``."""
    out = results[results.prior.isin(REPRESENTED)].copy()
    out["condition"] = out.prior + "@" + out.time_axis
    return out


def excess_summary(results: pd.DataFrame, arm: str = "base") -> pd.DataFrame:
    """Median and quartiles of ``excess`` per condition and model, over the cells of ``arm``."""
    cells = results[results.arm == arm]
    g = cells.groupby(["condition", "model"]).excess
    return pd.DataFrame(
        {"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "n": g.size()}
    ).reset_index()


def versus_model(results: pd.DataFrame, reference: str, arm: str = "base") -> pd.DataFrame:
    """Per cell of ``arm`` and model other than ``reference``: ``lr``, the log of its RMSE over the
    reference's on the same dataset and split."""
    cells = results[results.arm == arm]
    index = ["condition", "dataset", "split"]
    wide = cells.pivot_table(index=index, columns="model", values="metric_error")
    ref = wide.pop(reference)
    lr = np.log(wide.div(ref, axis=0))
    return lr.reset_index().melt(id_vars=index, var_name="model", value_name="lr").dropna()


def versus_arm(results: pd.DataFrame, arm: str, base: str = "base") -> pd.DataFrame:
    """Per model and cell: ``lr``, the log of its RMSE on ``arm`` over its RMSE on ``base``."""
    index = ["condition", "model", "dataset", "split"]
    wide = results.pivot_table(index=index, columns="arm", values="metric_error")
    return np.log(wide[arm] / wide[base]).rename("lr").reset_index().dropna()


def ratio_summary(log_ratios: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per condition and model: the geometric-mean ratio and its 95% bootstrap interval over datasets.

    ``log_ratios`` has columns condition, model, dataset and ``lr`` (one row per cell).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (condition, model), g in log_ratios.groupby(["condition", "model"]):
        per_dataset = g.groupby("dataset").lr.mean().to_numpy()
        draws = rng.choice(per_dataset, size=(n_boot, len(per_dataset)), replace=True).mean(axis=1)
        rows.append(
            {
                "condition": condition,
                "model": model,
                "ratio": float(np.exp(per_dataset.mean())),
                "lo": float(np.exp(np.quantile(draws, 0.025))),
                "hi": float(np.exp(np.quantile(draws, 0.975))),
                "n_datasets": len(per_dataset),
                "n_cells": len(g),
            }
        )
    return pd.DataFrame(rows)
