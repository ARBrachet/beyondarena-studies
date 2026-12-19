from __future__ import annotations

import numpy as np
import pandas as pd

from beyondarena_studies.studies.time_ablation.diagnostics import date_determined_columns


def frame(n_days: int = 60, rows_per_day: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    date = pd.Series(pd.date_range("2014-01-01", periods=n_days, freq="D")).repeat(rows_per_day).reset_index(drop=True)
    daily_rate = pd.Series(rng.normal(size=n_days)).repeat(rows_per_day).reset_index(drop=True)
    return pd.DataFrame(
        {
            "date": date,
            "usdrub": daily_rate,  # one value per day
            "month_name": date.dt.month_name(),  # one value per day, as a string
            "full_sq": rng.normal(size=len(date)),  # a property of the row
            "trend_feature": np.arange(len(date)) + rng.normal(size=len(date)),  # follows time, not fixed by it
            "constant": 1.0,
        }
    )


def test_finds_the_columns_fixed_by_the_timestamp_only():
    assert date_determined_columns(frame(), "date") == ["usdrub", "month_name"]


def test_missing_values_do_not_hide_a_date_determined_column():
    X = frame()
    X.loc[::3, "usdrub"] = np.nan
    assert "usdrub" in date_determined_columns(X, "date")


def test_distinct_timestamps_give_no_evidence():
    assert date_determined_columns(frame(rows_per_day=1), "date") == []
