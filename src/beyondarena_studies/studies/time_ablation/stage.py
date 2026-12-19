"""The AutoGluon stage of a time arm, run last in TabArena's model-agnostic preprocessing (``arms/stage.py``)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.features import AbstractFeatureGenerator

from beyondarena_studies.studies.time_ablation.arms import (
    TIME_ARMS,
    RandomDropArm,
    TimeArm,
    classify_time_columns,
    columns_to_drop,
    columns_to_shuffle,
    random_columns,
)
from beyondarena_studies.util import append_jsonl


class TimeArmGenerator(AbstractFeatureGenerator):
    """Drop or shuffle the time columns of a time arm, or drop random columns for a random-removal arm.

    A ``RandomDropArm`` drops as many columns as its matched time arm would drop from the same
    training frame, drawn with ``random_columns`` from every column (the time columns included), or
    with ``non_time`` from the columns that are not time columns.

    Fit on the training rows: the columns to drop are removed with AutoGluon's own mechanism
    (``_remove_features_in``), so ``transform`` drops them from the test rows too; the columns to
    shuffle are permuted across the training rows with a fixed seed. ``transform`` (test rows) leaves
    the remaining values unchanged.

    ``observe_raw`` records the raw datetime columns before the preprocessing starts, since the
    encoded columns no longer carry their dtype.
    """

    def __init__(
        self, arm: TimeArm | RandomDropArm | None = None, seed: int = 0, log_path: str | None = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.arm = arm or TimeArm("no change")
        self.seed = seed
        self.log_path = log_path
        self.datetime_columns: list[str] = []

    def observe_raw(self, X: pd.DataFrame) -> None:
        self.datetime_columns = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]

    def _fit_transform(self, X: pd.DataFrame, **kwargs) -> tuple[pd.DataFrame, dict]:
        time_columns = classify_time_columns(X.columns, self.datetime_columns)
        all_time = {*time_columns.original, *time_columns.added, *time_columns.proxies}
        if isinstance(self.arm, RandomDropArm):
            n = len(columns_to_drop(TIME_ARMS[self.arm.matched], time_columns))
            pool = [c for c in X.columns if c not in all_time] if self.arm.non_time else X.columns
            drop = random_columns(pool, n, self.arm.draw)
        else:
            drop = columns_to_drop(self.arm, time_columns)
        self._remove_features_in(drop)
        X = X[self.features_in]

        shuffle = [] if isinstance(self.arm, RandomDropArm) else columns_to_shuffle(self.arm, time_columns)
        shuffle = [c for c in shuffle if c in X.columns]
        if shuffle:
            # One permutation for all the time columns, so they stay consistent with each other
            # and only lose their link to the other columns and to the label.
            permutation = np.random.default_rng(self.seed).permutation(len(X))
            X = X.copy()
            X[shuffle] = X[shuffle].to_numpy()[permutation]

        if self.log_path:
            record = {
                "arm": asdict(self.arm),
                "n_rows": len(X),
                "datetime_columns": self.datetime_columns,
                "original": list(time_columns.original),
                "added": list(time_columns.added),
                "proxies": list(time_columns.proxies),
                "dropped": drop,
                "n_time_dropped": sum(c in all_time for c in drop),
                "shuffled": shuffle,
                "n_features_out": X.shape[1],
            }
            append_jsonl(Path(self.log_path), record)
        return X, self.feature_metadata_in.type_group_map_special

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X

    @staticmethod
    def get_default_infer_features_in_args() -> dict:
        return {}

    def _more_tags(self) -> dict:
        return {"feature_interactions": False}
