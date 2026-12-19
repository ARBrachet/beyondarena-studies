"""Preprocessed features per (dataset, arm, split), for the single-fit models.

Each table is what a model would receive inside the benchmark: TabArena's model-agnostic
preprocessing, with the task's group and time columns, plus the arm's stage, fit on the outer training
rows and applied to the test rows (as AutoGluon's learner does). Writing them once lets every
single-fit model read the same table, and lets both environments (main and Kumo) share it.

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


def export_features(
    task: LoadedTask, arm: str, split: Split, features_dir: Path, *, log_path: Path | None = None
) -> Path:
    """Preprocess one split under ``arm`` and write it. Does nothing if the table exists."""
    from tabarena.legacy.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing
    from tabarena.legacy.benchmark.preprocessing.pipeline import build_feature_generator

    from beyondarena_studies.arms.registry import get_arm
    from beyondarena_studies.arms.stage import use_arm

    out = table_dir(features_dir, task.dataset, arm, split)
    if (out / "meta.json").exists():
        return out

    X, y, X_test, y_test = task.train_test(split)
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
        "n_train": len(X_train_p),
        "n_test": len(X_test_p),
        "n_features": X_train_p.shape[1],
        "columns": list(map(str, X_train_p.columns)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_features(features_dir: Path, dataset: str, arm: str, split: Split) -> FeatureTable | None:
    """Read one table, or None if it was not exported."""
    d = table_dir(features_dir, dataset, arm, split)
    if not (d / "meta.json").exists():
        return None
    return FeatureTable(
        X_train=pd.read_parquet(d / "X_train.parquet"),
        y_train=pd.read_parquet(d / "y_train.parquet")["y"].to_numpy(),
        X_test=pd.read_parquet(d / "X_test.parquet"),
        y_test=pd.read_parquet(d / "y_test.parquet")["y"].to_numpy(),
        meta=json.loads((d / "meta.json").read_text()),
    )
