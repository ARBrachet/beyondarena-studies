"""The temporal-priors datasets through Data Foundry and TabArena. Needs the main environment."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("data_foundry")
pytest.importorskip("tabarena")

from beyondarena_studies.config import Split, expand_datasets  # noqa: E402
from beyondarena_studies.data import synthetic  # noqa: E402
from beyondarena_studies.pipeline.features import export_features, load_features  # noqa: E402
from beyondarena_studies.studies.synthetic.generators import temporal_priors  # noqa: E402

TREND = next(
    n for n, d in temporal_priors.DEFINITIONS.items() if d.design.prior.name == "trend" and "_tiny_r0_hour_" in n
)
#: The time-column study's seasonal series 0 (tiny) on each of its axes.
SEASON_AXES = {
    d.design.time_axis.name: n
    for n, d in temporal_priors.DEFINITIONS.items()
    if d.design in temporal_priors.TIME_COLUMN_STUDY and d.design.prior.name == "season" and "_tiny_r0_" in n
}
#: The first 16 hex digits of the SHA-256 of the pattern study's 70 dataset names, sorted and joined by newlines:
#: the names its results are filed under.
PATTERN_STUDY_NAMES_SHA256 = "5b23a7f0f727d764"


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    src = synthetic.SyntheticSource(tmp_path_factory.mktemp("tasks"))
    src.prepare([TREND, *SEASON_AXES.values()])
    return src


def test_grid_names_are_unique_and_registered():
    names = list(temporal_priors.DEFINITIONS)
    # Pattern study: 7 priors x 2 sizes x 5 realizations; time-column study: trend on 4 more axes, season on 5.
    assert len(names) == len(set(names)) == 7 * 2 * 5 + (4 + 5) * 2 * 5
    registered = synthetic.discover_generators()
    assert set(names) <= set(registered)
    assert all(re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", n) for n in names)


def test_pattern_study_keeps_the_names_of_its_run():
    # The time-column study added fields to the time axis; the pattern study's names, which its results are
    # filed under, must not move.
    names = sorted(d.name for d in temporal_priors.PATTERN_STUDY)
    assert len(names) == 70
    assert hashlib.sha256("\n".join(names).encode()).hexdigest()[:16] == PATTERN_STUDY_NAMES_SHA256


def test_time_column_study_gives_the_same_series_other_time_columns():
    hourly = {(d.prior.name, d.size.name, d.realization): d for d in temporal_priors.PATTERN_STUDY}
    for design in temporal_priors.TIME_COLUMN_STUDY:
        a = hourly[(design.prior.name, design.size.name, design.realization)].build().frame
        b = design.build().frame
        pd.testing.assert_frame_equal(a.iloc[:, 1:], b.iloc[:, 1:])


def test_patterns_expand_against_the_registry():
    tiny = expand_datasets(["tp_trend_tiny_*_hour_*"], "synthetic")
    assert len(tiny) == 5 and all(n.startswith("tp_trend_tiny_r") for n in tiny)
    assert expand_datasets(["tp_trend_tiny_*_hour_*", TREND], "synthetic") == tiny  # no duplicates
    assert len(expand_datasets(["tp_trend_*", "tp_season_*"], "synthetic")) == 20 + 90
    with pytest.raises(ValueError, match="matches"):
        expand_datasets(["tp_nothing_*"], "synthetic")
    with pytest.raises(ValueError, match="synthetic"):
        expand_datasets(["tp_*"], "beyondarena")


def test_prepare_records_the_truth_and_no_check_warning(source):
    entry = json.loads(source.manifest_path.read_text())[TREND]
    assert entry["check_warnings"] == []
    record = json.loads((source.truth_dir / f"{TREND}.json").read_text())
    assert record["name"] == TREND and record["summary"]["prior"] == "trend"
    truth = pd.read_parquet(source.truth_dir / f"{TREND}.parquet")
    assert len(truth) == entry["rows"]
    table = source.dataset_table([TREND])
    assert table.loc[0, "dataset"] == TREND and "r2f0_oracle_rmse" in table.columns


def test_task_splits_are_the_designed_windows(source):
    task = source.load(TREND)
    design = temporal_priors.DEFINITIONS[TREND].design
    truth = pd.read_parquet(source.truth_dir / f"{TREND}.parquet")
    assert task.problem_type == "regression"
    assert task.validation_metadata.time_on == "date"
    for window in design.windows():
        X, y, X_test, y_test = task.train_test(Split.parse(window.split))
        assert len(X) == window.train_stop and len(X_test) == window.test_stop - window.test_start
        assert X["date"].max() < X_test["date"].min()
        expected = truth.iloc[window.test_start : window.test_stop]
        np.testing.assert_array_equal(X_test["date"].to_numpy(), expected["date"].to_numpy())
        np.testing.assert_allclose(np.asarray(y_test, dtype=float), expected["y"].to_numpy())


def test_arms_leave_the_intended_columns(source, tmp_path):
    task = source.load(TREND)
    for arm in ["base", "no_both"]:
        export_features(task, arm, Split(0, 0), tmp_path, shuffle_features=False)
    base = load_features(tmp_path, TREND, "base", Split(0, 0))
    no_both = load_features(tmp_path, TREND, "no_both", Split(0, 0))
    assert "date_total_seconds" in base.X_train.columns
    assert {"x1", "x2", "x3"} <= set(base.X_train.columns)
    assert sorted(no_both.X_train.columns) == ["x1", "x2", "x3"]


@pytest.mark.parametrize("axis", ["day", "minute", "aligned", "index", "unix"])
def test_experiment_b_axes_pass_data_foundry_and_the_arms(source, tmp_path, axis):
    name = SEASON_AXES[axis]
    assert json.loads(source.manifest_path.read_text())[name]["check_warnings"] == []
    task = source.load(name)
    column = temporal_priors.DEFINITIONS[name].design.time_axis.column
    assert task.validation_metadata.time_on == column
    X, _, X_test, _ = task.train_test(Split(0, 0))
    assert X[column].max() < X_test[column].min()
    for arm in ["base", "no_both"]:
        export_features(task, arm, Split(0, 0), tmp_path, shuffle_features=False)
    base = load_features(tmp_path, name, "base", Split(0, 0))
    no_both = load_features(tmp_path, name, "no_both", Split(0, 0))
    time_features = set(base.X_train.columns) - {"x1", "x2", "x3"}
    if column == "date":
        assert "date_total_seconds" in time_features
    else:
        assert time_features == {"time_index"}  # a number: no calendar encoding
    assert sorted(no_both.X_train.columns) == ["x1", "x2", "x3"]
