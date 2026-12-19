from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondarena_studies.pipeline.features import FeatureTable
from beyondarena_studies.pipeline.single_fit import score, train_classes


def _table(y_train, y_test, problem_type):
    x = pd.DataFrame({"a": range(len(y_train))})
    meta = {"problem_type": problem_type}
    return FeatureTable(x, np.asarray(y_train), x.iloc[: len(y_test)], np.asarray(y_test), meta)


def test_binary_is_one_minus_auc():
    table = _table(["n", "y", "n", "y"], ["n", "y"], "binary")
    assert score(table, np.array([0.1, 0.9]), train_classes(table.y_train)) == ("roc_auc", 0.0)


def test_multiclass_is_log_loss_and_handles_a_test_only_class():
    table = _table(["a", "b", "c"], ["a", "c", "d"], "multiclass")
    proba = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.4, 0.3, 0.3]])
    metric, value = score(table, proba, train_classes(table.y_train))
    assert metric == "log_loss"
    assert value > -np.log(0.8)  # the row of class "d" (never seen in training) costs more than the others


def test_single_training_class_is_refused():
    with pytest.raises(ValueError):
        train_classes(np.array(["a", "a"]))
