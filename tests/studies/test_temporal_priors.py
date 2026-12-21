"""The temporal priors and the design of one dataset: numpy only, no Data Foundry."""

from __future__ import annotations

import dataclasses
import fnmatch
import math

import numpy as np
import pandas as pd
import pytest

from beyondarena_studies.studies.temporal_priors import design as design_module
from beyondarena_studies.studies.temporal_priors.design import SIZES, Design, Size, TimeAxis
from beyondarena_studies.studies.temporal_priors.priors import (
    AR1,
    Constant,
    GaussianProcess,
    LevelShift,
    LinearTrend,
    Seasonal,
)

TINY = SIZES["tiny"]
PRIORS = [
    Constant(),
    LinearTrend(),
    Seasonal(),
    AR1(),
    GaussianProcess(n_features=200),
    LevelShift(),
    LevelShift("test"),
]


def fresh_build(design: Design):
    """A build that bypasses the cache, to check that two builds agree."""
    return design_module._build.__wrapped__(design)


@pytest.mark.parametrize("prior", PRIORS, ids=lambda p: p.name)
def test_build_is_deterministic(prior):
    design = Design(prior, TINY, 1)
    first, second = fresh_build(design), fresh_build(design)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    pd.testing.assert_frame_equal(first.truth, second.truth)


@pytest.mark.parametrize("prior", PRIORS, ids=lambda p: p.name)
def test_frame_has_time_covariates_and_target(prior):
    realization = Design(prior, TINY, 0, n_covariates=2).build()
    frame = realization.frame
    assert list(frame.columns) == ["date", "x1", "x2", "y"]
    assert len(frame) == TINY.n_kept
    assert frame["date"].is_monotonic_increasing and frame["date"].is_unique
    assert np.isfinite(frame[["x1", "x2", "y"]].to_numpy()).all()
    assert (realization.truth["y"].to_numpy() == frame["y"].to_numpy()).all()


def test_time_axis_changes_the_timestamps_only():
    hourly = Design(LinearTrend(), TINY, 2)
    numeric = dataclasses.replace(hourly, time_axis=TimeAxis("idx", kind="numeric", offset=1000.0, scale=0.5))
    a, b = hourly.build(), numeric.build()
    assert hourly.name != numeric.name
    assert list(b.frame.columns) == ["time_index", "x1", "x2", "x3", "y"]
    pd.testing.assert_frame_equal(a.frame.drop(columns="date"), b.frame.drop(columns="time_index"))
    assert (b.frame["time_index"] == 1000.0 + 0.5 * a.truth["grid_index"]).all()
    assert a.record["splits"] == b.record["splits"]


def test_mixing_and_covariate_count_keep_the_rows_and_the_latents():
    base = Design(GaussianProcess(n_features=200), TINY, 3)
    for other in (dataclasses.replace(base, mixing=0.0), dataclasses.replace(base, n_covariates=5)):
        a, b = base.build(), other.build()
        assert (a.truth["grid_index"] == b.truth["grid_index"]).all()
        assert a.record["latents"][:4] == b.record["latents"][:4]


def test_no_mixing_leaves_each_series_its_own_latent():
    realization = Design(LinearTrend(), TINY, 0, mixing=0.0).build()
    target = realization.record["columns"]["y"]
    params = realization.record["latents"][target]
    n_grid = realization.record["grid"]["n_grid"]
    expected = params["level"] + params["rise"] * realization.truth["grid_index"] / (n_grid - 1)
    np.testing.assert_allclose(realization.truth["y_clean"], expected)


def test_windows_put_every_training_row_before_the_test_rows():
    design = Design(Constant(), TINY, 0, gap=10)
    realization = design.build()
    kept = realization.truth["grid_index"].to_numpy()
    assert [s["train_rows"] for s in realization.record["splits"]] == [690, 590, 490]
    for split in realization.record["splits"]:
        assert split["test_rows"] == TINY.window
        assert kept[split["train_stop"] - 1] < kept[split["test_start"]]
        assert split["cutoff_index"] == kept[split["test_start"]]


def test_kept_fractions_spread_over_the_realizations():
    fractions = [Design(Constant(), TINY, r).build().record["summary"]["kept_fraction"] for r in range(5)]
    assert fractions == sorted(fractions)
    assert 0.049 < fractions[0] and fractions[-1] < 0.91


def test_level_shift_in_training_range_is_seen_by_every_split():
    record = Design(LevelShift("train"), TINY, 0).build().record
    oldest = record["splits"][-1]
    assert record["change_point"] < oldest["last_train_index"]
    assert all(s["post_shift_train_rows"] > 0 for s in record["splits"])


def test_level_shift_in_test_window_is_unseen_by_the_oldest_split():
    train_variant = Design(LevelShift("train"), TINY, 0).build()
    realization = Design(LevelShift("test"), TINY, 0).build()
    record = realization.record
    oldest = record["splits"][-1]
    assert oldest["cutoff_index"] <= record["change_point"] <= oldest["last_test_index"]
    assert oldest["post_shift_train_rows"] == 0
    assert record["splits"][1]["post_shift_train_rows"] > 0  # the next split trains on the oldest window
    # Both variants share their family's streams: same rows, same shifts, only the change point moves.
    assert (realization.truth["grid_index"] == train_variant.truth["grid_index"]).all()
    shifts = [p["shift"] for p in record["latents"]]
    assert shifts == [p["shift"] for p in train_variant.record["latents"]]


def test_derived_parameters_map_to_the_grid_index():
    trend = Design(LinearTrend(), TINY, 0).build().record
    n_grid = trend["grid"]["n_grid"]
    for params in trend["latents"]:
        assert math.isclose(params["slope_per_step"] * (n_grid - 1), params["rise"])
    season = Design(Seasonal(), TINY, 0).build().record
    for params in season["latents"]:
        assert math.isclose(params["period_steps"] * params["cycles"], season["grid"]["n_grid"] - 1)


def test_seasonal_fixed_period():
    prior = Seasonal(period_steps=7)
    params = prior.draw(np.random.default_rng(0))
    signal = prior.signal(params, 70, np.random.default_rng(1))
    np.testing.assert_allclose(signal[:63], signal[7:70], atol=1e-9)
    assert prior.name == "season_p7"


def test_ar1_has_its_autocorrelation_and_marginal_sd():
    prior = AR1()
    x = prior.signal({"level": 0.0, "rho": 0.9, "sd": 1.0}, 200_000, np.random.default_rng(0))
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1] - 0.9) < 0.01
    assert abs(x.std() - 1.0) < 0.05


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_gaussian_process_matches_its_kernel(kernel):
    """Over many draws, the covariance at lag h of the length scale is the kernel's: exp(-1/2) for the RBF
    kernel, (1 + sqrt(5) + 5/3) * exp(-sqrt(5)) for Matern-5/2."""
    prior = GaussianProcess(kernel=kernel, n_features=500)
    n, ell = 101, 0.1
    params = {"level": 0.0, "amplitude": 1.0, "length_scale": ell, "kernel": kernel}
    draws = np.array([prior.signal(params, n, np.random.default_rng(s)) for s in range(400)])
    lag = 10  # u steps of 0.01: a lag of one length scale
    covariance = np.mean(draws[:, :-lag] * draws[:, lag:])
    expected = math.exp(-0.5) if kernel == "rbf" else (1 + math.sqrt(5) + 5 / 3) * math.exp(-math.sqrt(5))
    assert abs(np.mean(draws**2) - 1.0) < 0.1
    assert abs(covariance - expected) < 0.06


def test_invalid_designs_are_refused():
    with pytest.raises(ValueError, match="covariate"):
        Design(Constant(), TINY, 0, n_covariates=0)
    with pytest.raises(ValueError, match="oldest split"):
        Design(Constant(), Size("toy", 400, 100), 0)
    with pytest.raises(ValueError, match="realization"):
        Design(Constant(), TINY, 5)


def test_timestamps_past_pandas_range_are_refused():
    weekly = TimeAxis("week", interval="7D", origin="2000-01-01")
    with pytest.raises(ValueError, match="pandas"):
        weekly.stamps(np.array([0, 20_000]))


def test_names_are_snake_case_and_change_with_the_design():
    design = Design(LevelShift("test"), TINY, 4)
    assert design.name.startswith("tp_shift_test_tiny_r4_hour_")
    assert design.name == design.name.lower() and " " not in design.name
    assert dataclasses.replace(design, mixing=0.2).name != design.name


def test_axes_without_period_length_keep_their_names():
    # Two of the names the pattern study's results are filed under.
    assert Design(LinearTrend(), TINY, 0).name == "tp_trend_tiny_r0_hour_d96d9b"
    assert Design(Seasonal(), SIZES["small"], 0).name == "tp_season_small_r0_hour_8fbaec"


@pytest.mark.parametrize("axis", sorted(design_module.TIME_AXES))
def test_every_axis_keeps_the_values_of_the_hourly_series(axis):
    hourly = Design(Seasonal(), TINY, 4).build()
    other = Design(Seasonal(), TINY, 4, time_axis=design_module.TIME_AXES[axis]).build()
    pd.testing.assert_frame_equal(hourly.frame.iloc[:, 1:], other.frame.iloc[:, 1:])
    assert hourly.record["splits"] == other.record["splits"]


def test_aligned_axis_makes_the_target_period_one_day():
    record = Design(Seasonal(), SIZES["small"], 0, time_axis=design_module.TIME_AXES["aligned"]).build().record
    summary = record["summary"]
    assert math.isclose(summary["latent_y_period_steps"] * summary["seconds_per_step"], 86400, rel_tol=1e-6)


def test_aligned_axis_needs_a_seasonal_prior():
    with pytest.raises(ValueError, match="seasonal period"):
        Design(LinearTrend(), TINY, 0, time_axis=design_module.TIME_AXES["aligned"])
    with pytest.raises(ValueError, match="datetime"):
        TimeAxis("bad", kind="numeric", period_length="1D")


def test_a_prefix_names_a_variant_apart_and_keeps_the_rows():
    plain = Design(Seasonal(), SIZES["tiny"], 0)
    variant = Design(Seasonal(), SIZES["tiny"], 0, prefix="tpvar")
    assert plain.name.startswith("tp_season_tiny_r0_hour_")
    assert variant.name.startswith("tpvar_season_tiny_r0_hour_") and variant.spec_hash != plain.spec_hash
    assert not fnmatch.fnmatch(variant.name, "tp_*_hour_*")
    pd.testing.assert_frame_equal(variant.build().frame, plain.build().frame)
    with pytest.raises(ValueError, match="prefix"):
        Design(Seasonal(), SIZES["tiny"], 0, prefix="tp_var")
