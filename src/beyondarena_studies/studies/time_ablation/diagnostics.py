"""Checks on the raw splits that explain an arm's effect, independent of any model.

* ``time_range``: where the test rows fall in time relative to the training rows. A temporal split
  usually puts them after; on hotel_booking they fall inside the training range.
* ``date_determined_columns``: columns that take one value per timestamp, so the timestamp fixes them
  and they give the date even with the date columns removed (sberbank's macroeconomic indicators,
  hotel_booking's arrival date parts). ``no_time`` removes them (``arms.TIME_PROXY_COLUMNS``).
* ``label_rate_by_month``: the positive rate per month in the training and the test rows. On
  hotel_booking the training rows that arrive in the test months are mostly cancelled bookings, while
  the test rows are not, so a model that can match the test rows' date to those training rows is
  misled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beyondarena_studies.config import Split
from beyondarena_studies.data.task import LoadedTask


def datetime_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]


def time_range(task: LoadedTask, split: Split) -> pd.DataFrame:
    """Per raw datetime column: the training and test ranges, and the share of test rows outside the first."""
    X, _, X_test, _ = task.train_test(split)
    rows = []
    for column in datetime_columns(X):
        train, test = X[column].dropna(), X_test[column].dropna()
        rows.append(
            {
                "dataset": task.dataset,
                "split": str(split),
                "column": column,
                "train_min": train.min(),
                "train_max": train.max(),
                "test_min": test.min(),
                "test_max": test.max(),
                "test_after_train_pct": round(100 * float((test > train.max()).mean()), 1),
                "test_before_train_pct": round(100 * float((test < train.min()).mean()), 1),
            }
        )
    return pd.DataFrame(rows)


def date_determined_columns(X: pd.DataFrame, date_column: str, *, min_share: float = 0.99) -> list[str]:
    """Columns of ``X`` that take a single value per timestamp of ``date_column``.

    Only timestamps with at least two non-missing values of a column count, so a dataset whose
    timestamps are all distinct gives no evidence and returns nothing. A column qualifies when it has
    one value in at least ``min_share`` of those timestamps and more than one value overall. Any dtype
    is checked, the datetime columns excepted.
    """
    found = []
    for column in X.columns:
        if column == date_column or pd.api.types.is_datetime64_any_dtype(X[column]):
            continue
        values = X[column]
        if values.nunique() < 2:
            continue
        observed = values.notna().groupby(X[date_column]).sum()
        per_timestamp = values.groupby(X[date_column]).nunique(dropna=True)[observed >= 2]
        if len(per_timestamp) and (per_timestamp <= 1).mean() >= min_share:
            found.append(column)
    return found


def date_determined_columns_of_split(task: LoadedTask, split: Split) -> list[str]:
    """``date_determined_columns`` on the training rows of one split, for each raw datetime column (or
    the numeric time column of the task), in first-found order."""
    X, _, _, _ = task.train_test(split)
    dates = datetime_columns(X)
    time_on = getattr(task.validation_metadata, "time_on", None)
    if time_on in X.columns and time_on not in dates:
        dates.append(time_on)
    found: list[str] = []
    for date_column in dates:
        found += [c for c in date_determined_columns(X, date_column) if c not in found and c not in dates]
    return found


def label_rate_by_month(task: LoadedTask, split: Split, date_column: str | None = None) -> pd.DataFrame:
    """Binary tasks: rows and positive rate per month of ``date_column``, for the training and the test rows."""
    X, y, X_test, y_test = task.train_test(split)
    date_column = date_column or datetime_columns(X)[0]
    positive = np.unique(np.asarray(y))[1]
    frames = []
    for part, features, labels in [("train", X, y), ("test", X_test, y_test)]:
        frame = pd.DataFrame(
            {"month": features[date_column].dt.to_period("M").astype(str), "positive": np.asarray(labels) == positive}
        )
        summary = frame.groupby("month").positive.agg(rows="size", positive_rate="mean").reset_index()
        frames.append(summary.assign(part=part))
    table = pd.concat(frames).pivot_table(index="month", columns="part", values=["rows", "positive_rate"])
    table.columns = [f"{part}_{value}" for value, part in table.columns]
    return table.reset_index()
