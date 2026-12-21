"""Preprocessed features per (dataset, arm, split), for the single-fit models.

Each table is what a model would receive inside the benchmark: TabArena's model-agnostic
preprocessing, with the task's group and time columns, plus the arm's stage, fit on the outer training
rows and applied to the test rows (as AutoGluon's learner does). Writing them once lets every
single-fit model read the same table, and lets both environments (main and Kumo) share it.

With ``shuffle_features``, the raw columns are first put in the order the benchmark's runner gives them
(``AbstractExecModel._shuffle_features``, seeded with the split's index), so the model sees the
columns in the benchmark's order. Some models depend on that order: Seldon embeds each column with
its neighbours in the table. A table records the setting in ``meta.json`` and is not reused under the
other one.

Parquet keeps the values of a categorical column but not always its type: integer and float
categories come back as numbers. ``meta.json`` records each categorical column's categories and
``load_features`` restores them, so the model gets the categorical columns the benchmark gives it.
Tables written before this record load with those columns as numbers, as their stored results used.

Layout: ``<features_dir>/<dataset>/<arm>/<split>/`` holds ``X_train.parquet``, ``X_test.parquet``,
``y_train.parquet``, ``y_test.parquet`` and ``meta.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from beyondarena_studies.config import Split
from beyondarena_studies.data.task import LoadedTask


@dataclass
class FeatureTable:
    """One preprocessed split."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    meta: dict

    @property
    def is_regression(self) -> bool:
        return self.meta["problem_type"] == "regression"


def table_dir(features_dir: Path, dataset: str, arm: str, split: Split) -> Path:
    return features_dir / dataset / arm / str(split)


def benchmark_column_order(X: pd.DataFrame, X_test: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``X`` and ``X_test`` with their columns in the order the benchmark's runner fits them.

    Calls the runner's own shuffle (``fit_custom`` applies the same order to the test rows).
    """
    from types import SimpleNamespace

    from tabarena.legacy.benchmark.exec_models.base import AbstractExecModel

    runner = SimpleNamespace(shuffle_features=True)
    X, order = AbstractExecModel._shuffle_features(runner, X, split_seed=seed)
    return X, X_test[order]


def export_features(
    task: LoadedTask,
    arm: str,
    split: Split,
    features_dir: Path,
    *,
    shuffle_features: bool,
    log_path: Path | None = None,
) -> Path:
    """Preprocess one split under ``arm`` and write it. Does nothing if the table exists with the same
    ``shuffle_features``, and refuses a table written with the other setting."""
    from tabarena.legacy.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing
    from tabarena.legacy.benchmark.preprocessing.pipeline import build_feature_generator

    from beyondarena_studies.arms.registry import get_arm
    from beyondarena_studies.arms.stage import use_arm

    out = table_dir(features_dir, task.dataset, arm, split)
    if (out / "meta.json").exists():
        # Tables written before the setting existed kept the original order.
        written = json.loads((out / "meta.json").read_text()).get("shuffle_features", False)
        if written != shuffle_features:
            raise ValueError(
                f"{out} was written with shuffle_features={written}, the configuration asks for "
                f"{shuffle_features}: use another output_dir or set shuffle_features to match"
            )
        return out

    X, y, X_test, y_test = task.train_test(split)
    seed = task.split_seed(split) if shuffle_features else None
    if shuffle_features:
        X, X_test = benchmark_column_order(X, X_test, seed)
    vm = task.validation_metadata
    with use_arm(get_arm(arm), log_path=log_path), task.text_cache():
        generator = build_feature_generator(
            TabArenaModelAgnosticPreprocessing,
            {},
            group_cols=vm.group_on,
            group_labels=vm.group_labels,
            group_time_on=vm.group_time_on,
        )
        X_train_p = generator.fit_transform(X, y)
        X_test_p = generator.transform(X_test)

    out.mkdir(parents=True, exist_ok=True)
    X_train_p.reset_index(drop=True).to_parquet(out / "X_train.parquet")
    X_test_p.reset_index(drop=True).to_parquet(out / "X_test.parquet")
    # Labels as parquet, not .npy: string labels would need a pickle to load back.
    pd.DataFrame({"y": np.asarray(y)}).to_parquet(out / "y_train.parquet")
    pd.DataFrame({"y": np.asarray(y_test)}).to_parquet(out / "y_test.parquet")
    meta = {
        "dataset": task.dataset,
        "arm": arm,
        "split": str(split),
        "problem_type": task.problem_type,
        "eval_metric": task.eval_metric,
        "shuffle_features": shuffle_features,
        "shuffle_seed": seed,
        "n_train": len(X_train_p),
        "n_test": len(X_test_p),
        "n_features": X_train_p.shape[1],
        "columns": list(map(str, X_train_p.columns)),
        "categorical": categorical_dtypes(X_train_p),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def categorical_dtypes(X: pd.DataFrame) -> dict[str, dict]:
    """Each categorical column's categories, in order, and whether they are ordered."""
    return {
        str(c): {"categories": X[c].cat.categories.tolist(), "ordered": bool(X[c].cat.ordered)}
        for c in X.columns
        if isinstance(X[c].dtype, pd.CategoricalDtype)
    }


def restore_categorical(X: pd.DataFrame, categorical: dict[str, dict]) -> pd.DataFrame:
    """``X`` with the recorded categorical columns given back their categories."""
    for column, dtype in categorical.items():
        X[column] = X[column].astype(pd.CategoricalDtype(dtype["categories"], ordered=dtype["ordered"]))
    return X


def load_features(features_dir: Path, dataset: str, arm: str, split: Split) -> FeatureTable | None:
    """Read one table, or None if it was not exported."""
    d = table_dir(features_dir, dataset, arm, split)
    if not (d / "meta.json").exists():
        return None
    meta = json.loads((d / "meta.json").read_text())
    categorical = meta.get("categorical", {})
    return FeatureTable(
        X_train=restore_categorical(pd.read_parquet(d / "X_train.parquet"), categorical),
        y_train=pd.read_parquet(d / "y_train.parquet")["y"].to_numpy(),
        X_test=restore_categorical(pd.read_parquet(d / "X_test.parquet"), categorical),
        y_test=pd.read_parquet(d / "y_test.parquet")["y"].to_numpy(),
        meta=meta,
    )
