"""The diagnostic baselines through the single-fit path. Needs the main environment (torch, TabArena)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("tabarena")

from beyondarena_studies.config import HardwareConfig  # noqa: E402
from beyondarena_studies.pipeline.features import FeatureTable  # noqa: E402
from beyondarena_studies.pipeline.models import SINGLE_FIT_MODELS  # noqa: E402
from beyondarena_studies.pipeline.single_fit import fit_and_score  # noqa: E402


def trend_table() -> FeatureTable:
    rng = np.random.default_rng(0)
    t = np.arange(300.0)
    x1 = rng.normal(size=300)
    y = 2 + 0.01 * t + 0.5 * x1 + 0.1 * rng.normal(size=300)
    X = pd.DataFrame({"t": t, "x1": x1})
    return FeatureTable(
        X.iloc[:200], y[:200], X.iloc[200:].reset_index(drop=True), y[200:], {"problem_type": "regression"}
    )


def test_train_mean_predicts_the_training_mean(tmp_path):
    table = trend_table()
    record, predictions = fit_and_score(
        SINGLE_FIT_MODELS["TrainMean"], table, seed=0, hardware=HardwareConfig(num_gpus=0), work_dir=tmp_path
    )
    np.testing.assert_allclose(predictions, table.y_train.mean())
    assert record["metric"] == "rmse" and record["device"] == "cpu"


def test_linear_extrapolates_a_linear_trend(tmp_path):
    record, _ = fit_and_score(
        SINGLE_FIT_MODELS["Linear"], trend_table(), seed=0, hardware=HardwareConfig(num_gpus=0), work_dir=tmp_path
    )
    assert record["metric_error"] < 0.2  # the noise is 0.1; the mean predictor is off by about 1.5
