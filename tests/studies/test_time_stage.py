"""The AutoGluon stage on a small frame. Needs AutoGluon (either environment of envs/)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("autogluon.features")

from beyondarena_studies.studies.time_ablation.arms import RANDOM_ARMS, TIME_ARMS, TimeArm  # noqa: E402
from beyondarena_studies.studies.time_ablation.stage import TimeArmGenerator  # noqa: E402


@pytest.fixture
def frames():
    rng = np.random.default_rng(1)
    n = 50
    train = pd.DataFrame(
        {
            "d_total_seconds": np.arange(n, dtype=float),
            "d_year": np.repeat([2015.0, 2016.0], n // 2),
            "x": rng.normal(size=n),
        }
    )
    test = train.head(10).copy() + 1000
    return train, test


def fitted(arm, train):
    stage = TimeArmGenerator(
        arm=TIME_ARMS.get(arm) or RANDOM_ARMS.get(arm) or TimeArm("no change"), seed=0, verbosity=0
    )
    stage.observe_raw(pd.DataFrame({"d": pd.to_datetime(["2020-01-01"]), "other": [1]}))
    return stage, stage.fit_transform(train)


@pytest.mark.parametrize(
    ("arm", "kept"),
    [("base", ["d_total_seconds", "d_year", "x"]), ("no_orig", ["d_year", "x"]), ("no_both", ["x"])],
)
def test_drop_applies_to_train_and_test(frames, arm, kept):
    train, test = frames
    stage, out = fitted(arm, train)
    assert list(out.columns) == kept
    assert list(stage.transform(test).columns) == kept


def test_shuffle_permutes_time_columns_jointly_on_train_only(frames):
    train, test = frames
    stage, out = fitted("shuffle", train)
    pd.testing.assert_series_equal(out.x, train.x)  # other columns untouched
    assert not out.d_total_seconds.equals(train.d_total_seconds)
    assert sorted(out.d_total_seconds) == sorted(train.d_total_seconds)
    # Joint permutation: the (seconds, year) pairs of the training rows are preserved.
    pairs = set(zip(train.d_total_seconds, train.d_year, strict=True))
    assert set(zip(out.d_total_seconds, out.d_year, strict=True)) == pairs
    pd.testing.assert_frame_equal(stage.transform(test), test)  # test rows keep their values


@pytest.mark.parametrize("draw", range(3))
def test_random_arm_drops_as_many_columns_as_its_time_arm(frames, draw):
    train, test = frames
    stage, out = fitted(f"random_no_both_{draw}", train)
    assert out.shape[1] == train.shape[1] - 2  # no_both drops d_total_seconds and d_year
    assert list(stage.transform(test).columns) == list(out.columns)
    pd.testing.assert_frame_equal(out, train[out.columns])  # kept columns unchanged


@pytest.mark.parametrize("draw", range(3))
def test_non_time_random_arm_keeps_every_time_column(frames, draw):
    train, test = frames
    wide = train.assign(y=train.x * 2, z=train.x + 1)
    stage, out = fitted(f"random_nontime_no_both_{draw}", wide)
    assert out.shape[1] == wide.shape[1] - 2  # as many as no_both drops
    assert {"d_total_seconds", "d_year"} <= set(out.columns)  # drawn from x, y and z only
    assert list(stage.transform(test.assign(y=0.0, z=0.0)).columns) == list(out.columns)
