"""One dataset of the study: its design, and the build that turns it into rows and a record of the truth.

A design fixes a prior, a size, a realization index and a time axis, plus the controls shared by the
study (number of covariates, mixing strength, kept fraction range, signal-to-noise range, gap). ``build``
then runs, in this order:

1. The kept fraction ``p``, drawn on a log scale inside this realization's stratum of ``kept_fraction``
   (realization r of R gets the r-th of R equal slices), so the realizations of one prior spread from
   sparse to dense observation. The grid has ``N = round(n_kept / p)`` points.
2. The kept rows: ``n_kept`` grid indices drawn without replacement, sorted. Data Foundry's windows count
   kept rows from the newest (``unit="rows"``): split r tests rows ``[n_kept - (r+1)*w, n_kept - r*w)`` and
   trains on every kept row before them, less ``gap`` rows. Every training row precedes every test row.
3. ``K + 1`` latent series from the prior, each with its own parameters and innovations, on the whole grid.
4. Mixing: ``clean = M @ latents`` with ``M = (1 - m) * I + m * W`` (``W`` a random matrix with unit rows,
   each row of ``M`` rescaled to unit norm). ``m = 0`` keeps the series independent; ``m = 1`` makes each a
   random combination of all of them.
5. Observation noise per series: Gaussian, with standard deviation ``sd(clean series) / sqrt(snr)`` (1 /
   sqrt(snr) for a constant series), one ``snr`` per dataset.
6. One series, drawn at random, is the target ``y``; the others are the covariates ``x1 ... xK``, known at
   each row's time (known-future covariates, in the vocabulary of time series foundation models).
7. The timestamps of the kept rows, from the time axis alone: ``origin + i * interval``, or a numeric
   ``offset + scale * i``. An axis with a ``period_length`` sets its interval so that the target's own
   seasonal period lasts that long (one day: the period becomes a calendar unit). The timestamps do not
   touch the values, so two designs that differ only in their time axis give the same rows, targets and
   splits.

Every random step has its own named stream, seeded from ``(study_seed, prior family, size, realization,
stream name)`` with numpy's ``SeedSequence`` and PCG64, which draw the same numbers on every platform. The
streams do not depend on the time axis, the mixing strength or the number of covariates, so designs that
differ in one of these are paired: same kept rows, same latent series. Both level-shift variants share
their family's streams and differ only in where the change point falls.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from dataclasses import asdict, dataclass, field
from functools import cache
from typing import Literal

import numpy as np
import pandas as pd

from beyondarena_studies.studies.temporal_priors.priors import LevelShift, LogUniform, Prior, Seasonal

#: Part of every dataset's name hash: bump it when a change to the code changes what a design generates.
GENERATOR_VERSION = 1

#: The study's root seed.
STUDY_SEED = 20261218

#: Fewest training rows of the oldest split.
MIN_TRAIN_ROWS = 101


@dataclass(frozen=True)
class Size:
    """How many rows a dataset keeps, and its test windows (kept rows, newest first)."""

    name: str
    n_kept: int
    window: int
    n_windows: int = 3


#: BeyondArena's size buckets count the training rows of the largest split: tiny is 101 to 1,000, small
#: 1,001 to 10,000. Tiny trains on 500 / 600 / 700 rows, small on 5,000 / 5,500 / 6,000.
SIZES = {"tiny": Size("tiny", 800, 100), "small": Size("small", 6500, 500)}


@dataclass(frozen=True)
class TimeAxis:
    """The timestamps given to the grid: a datetime column ``date`` (``origin + i * interval``) or a numeric
    column ``time_index`` (``offset + scale * i``).

    ``period_length`` (datetime only, seasonal priors only) replaces ``interval`` by ``period_length / P``,
    with ``P`` the target's own period in grid steps, so that period lasts exactly ``period_length``.
    """

    name: str
    kind: Literal["datetime", "numeric"] = "datetime"
    interval: str = "1h"
    origin: str = "2020-01-01 00:00"
    offset: float = 0.0
    scale: float = 1.0
    period_length: str | None = None

    def __post_init__(self) -> None:
        if self.period_length is not None and self.kind != "datetime":
            raise ValueError(f"time axis {self.name}: period_length needs a datetime axis")

    @property
    def column(self) -> str:
        # ``time_index`` is one of the numeric time columns the time arms recognize (time_ablation/arms.py).
        return "date" if self.kind == "datetime" else "time_index"

    def describe(self) -> dict:
        """The axis as JSON-ready data. ``period_length`` appears only when set, so the axes that do not use
        it keep the description, and the dataset names, they had before it existed."""
        described = asdict(self)
        if self.period_length is None:
            del described["period_length"]
        return described

    def step(self, period_steps: float | None = None) -> pd.Timedelta:
        """The time between two grid points."""
        if self.period_length is None:
            return pd.Timedelta(self.interval)
        if period_steps is None:
            raise ValueError(f"time axis {self.name}: period_length needs the target's period")
        return pd.Timedelta(self.period_length) / period_steps

    def stamps(self, indices: np.ndarray, period_steps: float | None = None) -> pd.Series:
        if self.kind == "numeric":
            return pd.Series(self.offset + self.scale * indices.astype(float))
        origin, step = pd.Timestamp(self.origin), self.step(period_steps)
        if step.value * int(indices.max()) > (pd.Timestamp.max - origin).value:
            raise ValueError(
                f"time axis {self.name}: {int(indices.max())} steps of {self.interval} from {self.origin} pass the "
                f"last date pandas can hold ({pd.Timestamp.max:%Y-%m-%d})"
            )
        return pd.Series(origin + pd.to_timedelta(indices.astype(np.int64) * step.value, unit="ns"))


#: The time axes of the study. ``hour`` is the pattern study's. The time-column study gives the same series
#: other representations of time: other calendar units (``day``, ``minute``), a day-long target period
#: (``aligned``), and no calendar at all: the grid index (``index``) or Unix seconds of the hourly axis
#: (``unix``, the ``date_total_seconds`` feature of ``hour`` alone). The longest trend and seasonal grids
#: (87,405 points) end in 2259 on the daily axis, inside pandas' range.
TIME_AXES = {
    "hour": TimeAxis("hour"),
    "day": TimeAxis("day", interval="1D"),
    "minute": TimeAxis("minute", interval="1min"),
    "aligned": TimeAxis("aligned", period_length="1D"),
    "index": TimeAxis("index", kind="numeric"),
    "unix": TimeAxis("unix", kind="numeric", offset=float(pd.Timestamp("2020-01-01").timestamp()), scale=3600.0),
}


@dataclass(frozen=True)
class Window:
    """One outer split, as positions in the kept rows (Data Foundry's ``unit="rows"`` windows)."""

    split: str
    train_stop: int
    test_start: int
    test_stop: int


@dataclass(frozen=True)
class Realization:
    """A built dataset: the rows Data Foundry curates, the truth next to them, and the record of the draw."""

    frame: pd.DataFrame
    truth: pd.DataFrame
    record: dict


def _stream_key(part: str | int) -> int:
    return zlib.crc32(part.encode()) if isinstance(part, str) else int(part)


def mixing_matrix(n_series: int, strength: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``W`` (random, unit rows) and ``M = (1 - strength) * I + strength * W``, its rows rescaled to unit norm."""
    w = rng.standard_normal((n_series, n_series))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    m = (1 - strength) * np.eye(n_series) + strength * w
    return w, m / np.linalg.norm(m, axis=1, keepdims=True)


@dataclass(frozen=True)
class Design:
    """Everything that decides one dataset. ``name`` identifies it; ``build`` generates it."""

    prior: Prior
    size: Size
    realization: int
    time_axis: TimeAxis = field(default_factory=lambda: TIME_AXES["hour"])
    n_realizations: int = 5
    n_covariates: int = 3
    mixing: float = 0.5
    kept_fraction: tuple[float, float] = (0.05, 0.9)
    snr: LogUniform = LogUniform(2.0, 20.0)
    gap: int = 0
    study_seed: int = STUDY_SEED
    #: First part of the name. A variant of the study takes its own, so that the patterns of the existing
    #: configurations (``tp_*_hour_*``) do not select its datasets.
    prefix: str = "tp"

    def __post_init__(self) -> None:
        problems = []
        if not (self.prefix.isascii() and self.prefix.isalnum() and self.prefix.islower() and self.prefix[0].isalpha()):
            problems.append(f"prefix {self.prefix!r} is not lowercase letters and digits, starting with a letter")
        if not 0 <= self.realization < self.n_realizations:
            problems.append(f"realization {self.realization} is not in [0, {self.n_realizations})")
        if self.n_covariates < 1:
            problems.append("every dataset needs a covariate: without one, removing time leaves no feature")
        if not 0 <= self.mixing <= 1:
            problems.append(f"mixing {self.mixing} is not in [0, 1]")
        low, high = self.kept_fraction
        if not 0 < low <= high <= 1:
            problems.append(f"kept_fraction {self.kept_fraction} is not a range in (0, 1]")
        if self.gap < 0:
            problems.append(f"gap {self.gap} is negative")
        if self.time_axis.period_length is not None and not isinstance(self.prior, Seasonal):
            problems.append(f"time axis {self.time_axis.name} aligns a seasonal period: the prior has none")
        oldest_train = self.size.n_kept - self.size.n_windows * self.size.window - self.gap
        if oldest_train < MIN_TRAIN_ROWS:
            problems.append(f"the oldest split would train on {oldest_train} rows, fewer than {MIN_TRAIN_ROWS}")
        if problems:
            raise ValueError(f"design {self.prior.name} {self.size.name} r{self.realization}: " + "; ".join(problems))

    def describe(self) -> dict:
        """The design as JSON-ready data: what the name hash covers."""
        return {
            "generator_version": GENERATOR_VERSION,
            "study_seed": self.study_seed,
            "prior": self.prior.describe(),
            "size": asdict(self.size),
            "realization": self.realization,
            "n_realizations": self.n_realizations,
            "time_axis": self.time_axis.describe(),
            "n_covariates": self.n_covariates,
            "mixing": self.mixing,
            "kept_fraction": list(self.kept_fraction),
            "snr": asdict(self.snr),
            "gap": self.gap,
        } | ({"prefix": self.prefix} if self.prefix != "tp" else {})

    @property
    def spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.describe(), sort_keys=True).encode()).hexdigest()[:6]

    @property
    def name(self) -> str:
        """``<prefix>_<prior>_<size>_r<k>_<time axis>_<hash>``: unique and stable, Data Foundry's snake case."""
        parts = (self.prefix, self.prior.name, self.size.name, f"r{self.realization}", self.time_axis.name)
        return "_".join((*parts, self.spec_hash))

    @property
    def seed_key(self) -> tuple[int, ...]:
        """The ``SeedSequence`` spawn key every stream of this realization starts with."""
        return (_stream_key(self.prior.family), _stream_key(self.size.name), self.realization)

    def rng(self, *stream: str | int) -> np.random.Generator:
        """The generator of one named stream (``rng("params", 2)``: the parameters of latent series 2)."""
        key = self.seed_key + tuple(_stream_key(part) for part in stream)
        return np.random.default_rng(np.random.SeedSequence(self.study_seed, spawn_key=key))

    def windows(self) -> list[Window]:
        """The outer splits, newest first, as Data Foundry builds them from ``TemporalSplits(unit="rows")``."""
        n, w = self.size.n_kept, self.size.window
        return [
            Window(f"r{r}f0", n - (r + 1) * w - self.gap, n - (r + 1) * w, n - r * w)
            for r in range(self.size.n_windows)
        ]

    def build(self) -> Realization:
        return _build(self)


def _change_point(design: Design, kept: np.ndarray, windows: list[Window]) -> int:
    """A grid index between 20% and 80% of the oldest training range (``"train"``), or between 10% and 50% of
    the oldest test window (``"test"``)."""
    oldest, w = windows[-1], design.size.window
    if design.prior.where == "train":
        low, high = kept[int(0.2 * oldest.train_stop)], kept[int(0.8 * oldest.train_stop)]
    else:
        low, high = kept[oldest.test_start + int(0.1 * w)], kept[oldest.test_start + int(0.5 * w)]
    return int(design.rng("change_point").integers(low, high + 1))


@cache
def _build(design: Design) -> Realization:
    prior, size, n_series = design.prior, design.size, design.n_covariates + 1

    # 1-2. The grid and the kept rows.
    edges = np.linspace(*map(math.log, design.kept_fraction), design.n_realizations + 1)
    p = math.exp(design.rng("kept_fraction").uniform(edges[design.realization], edges[design.realization + 1]))
    n_grid = max(round(size.n_kept / p), size.n_kept)
    kept = np.sort(design.rng("subsample").choice(n_grid, size.n_kept, replace=False))
    windows = design.windows()
    change_point = _change_point(design, kept, windows) if isinstance(prior, LevelShift) else None

    # 3. The latent series.
    latents, latent_params = [], []
    for k in range(n_series):
        params = prior.draw(design.rng("params", k))
        if change_point is not None:
            params["change_point"] = change_point
        latents.append(prior.signal(params, n_grid, design.rng("innovations", k)))
        latent_params.append({**params, **prior.derived(params, n_grid)})

    # 4-5. Mixing and observation noise.
    w, m = mixing_matrix(n_series, design.mixing, design.rng("mixing"))
    clean = m @ np.vstack(latents)
    snr = design.snr.draw(design.rng("noise_level"))
    reference_sd = clean.std(axis=1)
    noise_sd = np.where(reference_sd > 1e-9, reference_sd, 1.0) / math.sqrt(snr)
    observed = clean + noise_sd[:, None] * design.rng("noise").standard_normal(clean.shape)

    # 6. The target and the covariates.
    target = int(design.rng("target").integers(n_series))
    covariates = [j for j in range(n_series) if j != target]
    columns = {"y": target, **{f"x{c + 1}": j for c, j in enumerate(covariates)}}

    # 7. The timestamps.
    period = Seasonal.period(latent_params[target], n_grid) if isinstance(prior, Seasonal) else None
    stamps = design.time_axis.stamps(kept, period)
    frame = pd.DataFrame({design.time_axis.column: stamps})
    for column, series in columns.items():
        if column != "y":
            frame[column] = observed[series, kept]
    frame["y"] = observed[target, kept]

    truth = pd.DataFrame({"position": np.arange(size.n_kept), "grid_index": kept, design.time_axis.column: stamps})
    for column, series in columns.items():
        truth[column] = observed[series, kept]
        truth[f"{column}_clean"] = clean[series, kept]

    record = _record(design, p, n_grid, kept, windows, change_point, latent_params, w, m, snr, noise_sd, columns, truth)
    return Realization(frame=frame, truth=truth, record=record)


def _record(design, p, n_grid, kept, windows, change_point, latent_params, w, m, snr, noise_sd, columns, truth) -> dict:
    """What was drawn: the parameters, the seeds, the splits, and a flat summary for the analysis."""
    target = columns["y"]
    error = truth["y"] - truth["y_clean"]
    axis = design.time_axis
    period = Seasonal.period(latent_params[target], n_grid) if isinstance(design.prior, Seasonal) else None
    # One grid step in the axis's unit: seconds for a datetime axis, the index step for a numeric one.
    seconds_per_step = axis.scale if axis.kind == "numeric" else axis.step(period).total_seconds()
    splits = []
    for win in windows:
        split = {
            **asdict(win),
            "train_rows": win.train_stop,
            "test_rows": win.test_stop - win.test_start,
            "last_train_index": int(kept[win.train_stop - 1]),
            "cutoff_index": int(kept[win.test_start]),
            "last_test_index": int(kept[win.test_stop - 1]),
            # The error of a model that knows the clean target: the noise it cannot predict.
            "oracle_rmse": float(np.sqrt(np.mean(error.iloc[win.test_start : win.test_stop] ** 2))),
        }
        if change_point is not None:
            split["post_shift_train_rows"] = int(np.sum(kept[: win.train_stop] >= change_point))
        if period is not None:
            split["target_cycles_in_train"] = (split["last_train_index"] + 1) / period
        splits.append(split)

    summary = {
        "dataset": design.name,
        "prior": design.prior.name,
        "family": design.prior.family,
        "size": design.size.name,
        "realization": design.realization,
        "time_axis": design.time_axis.name,
        "seconds_per_step": seconds_per_step,
        "n_grid": n_grid,
        "n_kept": design.size.n_kept,
        "kept_fraction": design.size.n_kept / n_grid,
        "n_covariates": design.n_covariates,
        "mixing": design.mixing,
        "snr": snr,
        "noise_sd_y": float(noise_sd[target]),
        "self_weight_y": float(m[target, target]),  # how much of y is its own latent series
        "change_point": change_point,
        **{f"latent_y_{k}": v for k, v in latent_params[target].items() if isinstance(v, (int, float))},
    }
    for split in splits:
        for key in ("train_rows", "cutoff_index", "oracle_rmse", "post_shift_train_rows", "target_cycles_in_train"):
            if key in split:
                summary[f"{split['split']}_{key}"] = split[key]

    return {
        "name": design.name,
        "spec_hash": design.spec_hash,
        "design": design.describe(),
        "seeds": {
            "study_seed": design.study_seed,
            "spawn_key": list(design.seed_key),
            "streams": "SeedSequence(study_seed, spawn_key + crc32 of each part of the stream name)",
        },
        "grid": {"n_grid": n_grid, "kept_fraction_drawn": p, "kept_fraction": design.size.n_kept / n_grid},
        "splits": splits,
        "latents": latent_params,
        "mixing": {"W": w.tolist(), "M": m.tolist()},
        "noise": {"snr": snr, "sd": noise_sd.tolist()},
        "columns": columns,
        "change_point": change_point,
        "summary": summary,
    }
