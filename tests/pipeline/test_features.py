"""The feature tables keep the dtypes the benchmark's preprocessing gives the model."""

from __future__ import annotations

import pandas as pd

from beyondarena_studies.pipeline.features import categorical_dtypes, restore_categorical


def test_categorical_columns_survive_the_parquet_round_trip(tmp_path):
    X = pd.DataFrame(
        {
            "station": pd.Categorical([3, 1, 2, 3], categories=[1, 2, 3]),  # integer categories
            "state": pd.Categorical([1.0, None, 4.0, 1.0], categories=[1.0, 4.0]),  # float, with a missing value
            "kind": pd.Categorical(["a", "b", "a", "c"], categories=["c", "b", "a"], ordered=True),
            "x": [0.5, 1.5, 2.5, 3.5],
        }
    )
    X.to_parquet(tmp_path / "X.parquet")
    back = pd.read_parquet(tmp_path / "X.parquet")
    assert not isinstance(back["station"].dtype, pd.CategoricalDtype)  # what parquet alone gives back

    restored = restore_categorical(back, categorical_dtypes(X))
    pd.testing.assert_frame_equal(restored, X)
