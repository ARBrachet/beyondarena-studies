"""A synthetic dataset through Data Foundry and TabArena, then the feature export. Needs the main environment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("data_foundry")
pytest.importorskip("tabarena")

from data_foundry.definition import TaskSummary  # noqa: E402
from data_foundry.definition.splits import Temporal, TemporalSplits  # noqa: E402

from beyondarena_studies.config import Split  # noqa: E402
from beyondarena_studies.data import synthetic  # noqa: E402
from beyondarena_studies.pipeline.features import export_features, load_features  # noqa: E402


class DriftToy(synthetic.SyntheticDataset):
    """Two years of daily rows; the positive rate rises with time."""

    unique_name = "test_drift_toy"
    sources = synthetic.generated_by("https://example.org/test-generator", "2026")
    target = "y"
    problem_type = "binary_classification"
    temporal = Temporal(on="date", splits=TemporalSplits(window=1, unit="months", n_windows=3))
    task_summary = TaskSummary(
        question="Is this row positive?",
        use_case="A test of the synthetic-dataset mechanism.",
        row="One sample.",
        predicted="A binary label.",
        known="The date and two features.",
        split="The newest months.",
        fit="approximate",
        fit_reason="A toy for the tests.",
    )
    seed = 0

    def generate(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        n = 2000
        date = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 730, n)), unit="D")
        x = rng.normal(size=(n, 2))
        y = (x[:, 0] + 0.5 * (date.year - 2020) + rng.normal(size=n) > 0.5).astype(int)
        return pd.DataFrame({"date": date, "x0": x[:, 0], "x1": x[:, 1], "y": y})


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    synthetic.register_synthetic(DriftToy)
    src = synthetic.SyntheticSource(tmp_path_factory.mktemp("tasks"))
    src.prepare(["test_drift_toy"])
    return src


def test_generation_is_deterministic():
    pd.testing.assert_frame_equal(DriftToy().generate(), DriftToy().generate())


def test_task_has_temporal_splits_and_time_validation(source):
    task = source.load("test_drift_toy")
    assert task.problem_type == "binary"
    assert task.validation_metadata.time_on == "date"
    for repeat in range(3):
        X, _, X_test, _ = task.train_test(Split(repeat, 0))
        assert X["date"].max() < X_test["date"].min()  # training rows all precede the test window


def test_prepare_reuses_the_built_task(source):
    first = source.manifest_path.read_text()
    source.prepare(["test_drift_toy"])
    assert source.manifest_path.read_text() == first


def test_export_applies_beyondarena_encoding_and_the_arm(source, tmp_path):
    task = source.load("test_drift_toy")
    for arm in ["base", "no_both"]:
        export_features(task, arm, Split(0, 0), tmp_path, shuffle_features=False)
    base = load_features(tmp_path, "test_drift_toy", "base", Split(0, 0))
    no_both = load_features(tmp_path, "test_drift_toy", "no_both", Split(0, 0))
    assert "date_total_seconds" in base.X_train.columns  # the benchmark's date encoding
    assert any(c.startswith("date_year") for c in base.X_train.columns)
    assert not any(c.startswith("date_") for c in no_both.X_train.columns)
    assert {"x0", "x1"} <= set(no_both.X_train.columns)


def test_export_puts_columns_in_the_benchmark_order(source, tmp_path):
    from beyondarena_studies.pipeline.features import benchmark_column_order

    task = source.load("test_drift_toy")
    split = Split(1, 0)
    X, _, X_test, _ = task.train_test(split)
    X_b, X_test_b = benchmark_column_order(X, X_test, task.split_seed(split))
    assert list(X_test_b.columns) == list(X_b.columns)
    assert sorted(X_b.columns) == sorted(X.columns)

    export_features(task, "base", split, tmp_path / "original", shuffle_features=False)
    export_features(task, "base", split, tmp_path / "benchmark", shuffle_features=True)
    original = load_features(tmp_path / "original", "test_drift_toy", "base", split)
    benchmark = load_features(tmp_path / "benchmark", "test_drift_toy", "base", split)
    assert benchmark.meta["shuffle_seed"] == task.split_seed(split)
    pd.testing.assert_frame_equal(benchmark.X_train[original.X_train.columns], original.X_train)
    pd.testing.assert_frame_equal(benchmark.X_test[original.X_test.columns], original.X_test)
    with pytest.raises(ValueError, match="shuffle_features"):
        export_features(task, "base", split, tmp_path / "benchmark", shuffle_features=False)
