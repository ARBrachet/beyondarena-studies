from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondarena_studies.studies.temporal_priors import figures, summaries

SPLITS = ("r0f0", "r1f0", "r2f0")


def toy_tables(factor: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four datasets per prior; XGBoost's error is ``factor`` times Seldon's on every cell, and the
    no_both arm doubles every error of the trend."""
    rng = np.random.default_rng(0)
    datasets, rows = [], []
    for prior in ("trend", "shift_test"):
        for k in range(4):
            name = f"tp_{prior}_tiny_r{k}_hour_abc{k}"
            record = {"dataset": name, "prior": prior, "size": "tiny"}
            for i, split in enumerate(SPLITS):
                record[f"{split}_oracle_rmse"] = 0.5
                record[f"{split}_post_shift_train_rows"] = (100 - 50 * i) if prior == "shift_test" else np.nan
            datasets.append(record)
            for split in SPLITS:
                seldon = rng.uniform(0.6, 1.2)
                for arm in ("base", "no_both"):
                    scale = 2.0 if (arm == "no_both" and prior == "trend") else 1.0
                    for model, error in (("Seldon", seldon), ("XGBoost", factor * seldon), ("TrainMean", 3.0)):
                        rows.append(
                            {"model": model, "dataset": name, "arm": arm, "split": split, "metric_error": error * scale}
                        )
    return pd.DataFrame(rows), pd.DataFrame(datasets)


def test_conditions_split_the_shift_of_the_test_windows_by_what_training_saw():
    results, datasets = toy_tables()
    r = summaries.with_design(results, datasets)
    shift = r[r.prior == "shift_test"].drop_duplicates(["dataset", "split"]).set_index("split").condition
    assert shift.loc["r2f0"].unique().tolist() == ["shift_test_unseen"]
    assert set(shift.loc[["r0f0", "r1f0"]]) == {"shift_test_seen"}
    assert set(r[r.prior == "trend"].condition) == {"trend"}
    assert np.allclose(r.excess, r.metric_error / 0.5)


def test_ratio_against_a_model_is_exact_when_the_ratio_is_constant():
    results, datasets = toy_tables(factor=1.5)
    s = summaries.ratio_summary(summaries.versus_model(summaries.with_design(results, datasets), "Seldon"))
    xgb = s[s.model == "XGBoost"]
    assert np.allclose(xgb[["ratio", "lo", "hi"]].to_numpy(), 1.5)
    assert set(xgb.condition) == {"trend", "shift_test_seen", "shift_test_unseen"}
    assert xgb.set_index("condition").n_cells.to_dict() == {
        "shift_test_seen": 8,
        "shift_test_unseen": 4,
        "trend": 12,
    }


def test_arm_effect_and_bootstrap_interval():
    results, datasets = toy_tables()
    r = summaries.with_design(results, datasets)
    s = summaries.ratio_summary(summaries.versus_arm(r, "no_both")).set_index(["condition", "model"])
    assert np.isclose(s.loc[("trend", "Seldon"), "ratio"], 2.0)
    assert np.isclose(s.loc[("shift_test_seen", "XGBoost"), "ratio"], 1.0)
    noisy = summaries.versus_model(r, "TrainMean")
    summary = summaries.ratio_summary(noisy).set_index(["condition", "model"]).loc[("trend", "Seldon")]
    assert summary.lo <= summary.ratio <= summary.hi


def test_write_figures_draws_every_result_figure(tmp_path):
    pytest.importorskip("matplotlib")
    results, datasets = toy_tables()
    paths = figures.write_figures(results, datasets, None, tmp_path)
    assert sorted(p.name for p in paths) == ["excess_error.png", "time_effect.png", "vs_seldon.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)


def axis_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The toy trend datasets under the hourly axis and under a row index, where removing time halves
    every error."""
    results, datasets = toy_tables()
    results, datasets = results[results.dataset.str.contains("trend")], datasets[datasets.prior == "trend"]
    datasets = datasets.assign(time_axis="hour")
    index_datasets = datasets.assign(dataset=datasets.dataset.str.replace("_hour_", "_index_"), time_axis="index")
    index_results = results.assign(dataset=results.dataset.str.replace("_hour_", "_index_"))
    index_results.loc[index_results.arm == "no_both", "metric_error"] /= 4.0
    return pd.concat([results, index_results]), pd.concat([datasets, index_datasets])


def test_representation_panels_key_each_prior_by_its_time_axis():
    results, datasets = axis_tables()
    rep = summaries.with_representation(summaries.with_design(results, datasets))
    s = summaries.ratio_summary(summaries.versus_arm(rep, "no_both")).set_index(["condition", "model"])
    assert np.isclose(s.loc[("trend@hour", "Seldon"), "ratio"], 2.0)
    assert np.isclose(s.loc[("trend@index", "Seldon"), "ratio"], 0.5)
    labels, layout = figures.representation_panels(rep)
    assert layout == [["trend@hour", "trend@index"]]
    assert labels["trend@index"] == "Linear trend: row index"


def test_write_figures_adds_the_representation_figures_when_there_are_several_axes(tmp_path):
    pytest.importorskip("matplotlib")
    results, datasets = axis_tables()
    paths = figures.write_figures(results, datasets, None, tmp_path)
    assert sorted(p.name for p in paths) == [
        "excess_error.png",
        "representation_excess_error.png",
        "representation_time_effect.png",
        "representation_vs_seldon.png",
        "time_effect.png",
        "vs_seldon.png",
    ]
