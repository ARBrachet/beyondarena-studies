from __future__ import annotations

import gzip
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from beyondarena_studies.analysis.results import collect_bagged, dataset_names, load_result


class RunsCode:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def write_result(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(payload, f)


def test_restricted_unpickler_refuses_code(tmp_path):
    path = tmp_path / "results.pkl"
    write_result(path, {"metric_error": 0.1, "x": RunsCode()})
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_result(path)


def test_collect_bagged_reads_tabarena_layout(tmp_path):
    result = {
        "framework": "XGBoost_c1_BAG_L1",
        "task_metadata": {"name": "kick-57821d387256", "repeat": 2, "fold": 0},
        "metric": "roc_auc",
        "metric_error": 0.25,
        "time_train_s": 12.0,
        "predictions": np.zeros(3),
    }
    write_result(tmp_path / "no_both" / "data" / "XGBoost_c1_BAG_L1" / "task" / "2" / "results.pkl", result)
    df = collect_bagged(tmp_path)
    assert df.iloc[0][["model", "arm", "split", "metric_error"]].tolist() == ["XGBoost", "no_both", "r2f0", 0.25]


def test_dataset_names_drop_the_task_id_of_synthetic_tasks():
    names = pd.Series(
        ["kick-57821d387256", "tp_trend_tiny_r0_hour_d96d9b-f5373aba4a6c", "tp_trend_tiny_r0_hour_d96d9b"]
    )
    configured = ("kick-57821d387256", "tp_trend_tiny_r0_hour_d96d9b")
    assert dataset_names(names, configured).tolist() == [
        "kick-57821d387256",
        "tp_trend_tiny_r0_hour_d96d9b",
        "tp_trend_tiny_r0_hour_d96d9b",
    ]
    assert dataset_names(pd.Series(["other-57821d387256"]), configured).tolist() == ["other-57821d387256"]


def test_collect_bagged_names_wrapped_models_without_the_tabarena_prefix(tmp_path):
    result = {
        "framework": "TA-Seldon-Mini_c1_BAG_L1",
        "task_metadata": {"name": "kick-57821d387256", "repeat": 0, "fold": 0},
        "metric": "roc_auc",
        "metric_error": 0.25,
    }
    write_result(tmp_path / "base" / "data" / "TA-Seldon-Mini_c1_BAG_L1" / "task" / "0_0" / "results.pkl", result)
    assert collect_bagged(tmp_path).model.tolist() == ["Seldon-Mini"]
