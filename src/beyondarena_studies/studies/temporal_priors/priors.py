"""The prior families: the latent signal of one series on the regular grid ``i = 0, ..., N - 1``.

A prior is a family of data-generating processes with a distribution over its parameters. ``draw`` takes
the parameters of one series from that distribution (the *parameter* stream); ``signal`` returns the
series' latent trajectory on the whole grid, drawing any innovation from the *innovation* stream. The
parameters stay fixed within a series; only ``LevelShift`` changes them, at its change point.

Positions in the series are measured by ``u = i / (N - 1)``, from 0 to 1, for the quantities that should
not depend on how dense the grid is: the rise of a trend, the number of seasonal cycles, the length scale
of a Gaussian process. A series of N = 16,000 points and one of N = 900 points then hold the same number
of cycles, and the kept fraction of the design changes only how densely they are observed. ``derived``
gives the same quantities per grid step (a trend's slope per step, a cycle's period in steps), which is
how they map to the spec's ``y(i) = a*i + b`` and ``sin(2*pi*i/P + phi)``. The AR coefficient is per grid
step by definition: neighbouring kept rows, ``1/p`` steps apart on average, correlate about ``rho**(1/p)``.

Observation noise is not part of the latent signal: ``design.py`` adds it after mixing the series.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Uniform:
    low: float
    high: float

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True)
class LogUniform:
    low: float
    high: float

    def draw(self, rng: np.random.Generator) -> float:
        return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))


@dataclass(frozen=True)
class SignedUniform:
    """A magnitude uniform in ``[low, high]`` with a random sign."""

    low: float
    high: float

    def draw(self, rng: np.random.Generator) -> float:
        magnitude = rng.uniform(self.low, self.high)
        return float(magnitude if rng.random() < 0.5 else -magnitude)


Distribution = Uniform | LogUniform | SignedUniform


def grid_position(n: int) -> np.ndarray:
    """``u = i / (N - 1)`` for ``i = 0, ..., N - 1``."""
    return np.arange(n, dtype=float) / (n - 1)


class Prior(ABC):
    """A family of latent series. Subclasses are frozen dataclasses whose fields are the distributions."""

    #: The family's name, shared by its variants (``LevelShift`` in the training range or the test range).
    family: str

    @property
    def name(self) -> str:
        """The name in dataset names: the family, plus the variant if any."""
        return self.family

    @abstractmethod
    def draw(self, rng: np.random.Generator) -> dict:
        """The parameters of one series."""

    @abstractmethod
    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        """The latent trajectory on the grid of ``n`` points; ``rng`` is the series' innovation stream."""

    def derived(self, params: dict, n: int) -> dict:
        """The parameters per grid step, for a grid of ``n`` points."""
        return {}

    def describe(self) -> dict:
        """The prior's configuration (its distributions), for the dataset's record and its name hash."""
        return {"family": self.family, "name": self.name, **asdict(self)}


@dataclass(frozen=True)
class Constant(Prior):
    """``y = level``: the stationary baseline."""

    family = "const"
    level: Distribution = Uniform(-3.0, 3.0)

    def draw(self, rng: np.random.Generator) -> dict:
        return {"level": self.level.draw(rng)}

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.full(n, params["level"])


@dataclass(frozen=True)
class LinearTrend(Prior):
    """``y = level + rise * u``: linear extrapolation. ``rise`` is the change over the whole series."""

    family = "trend"
    level: Distribution = Uniform(-3.0, 3.0)
    rise: Distribution = SignedUniform(1.0, 5.0)

    def draw(self, rng: np.random.Generator) -> dict:
        return {"level": self.level.draw(rng), "rise": self.rise.draw(rng)}

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        return params["level"] + params["rise"] * grid_position(n)

    def derived(self, params: dict, n: int) -> dict:
        # y(i) = a * i + b on the original index.
        return {"slope_per_step": params["rise"] / (n - 1), "intercept": params["level"]}


@dataclass(frozen=True)
class Seasonal(Prior):
    """``y = level + amplitude * sin(2*pi*cycles*u + phase)``: periodicity and phase extrapolation.

    ``period_steps`` fixes the period in grid steps instead (``sin(2*pi*i/P + phase)``), for conditions
    whose period must line up with a calendar cycle of the time axis (7 steps of a day: the weekday).
    """

    family = "season"
    level: Distribution = Uniform(-3.0, 3.0)
    amplitude: Distribution = Uniform(0.5, 2.0)
    cycles: Distribution = LogUniform(2.0, 30.0)
    phase: Distribution = Uniform(0.0, 2 * math.pi)
    period_steps: float | None = None

    @property
    def name(self) -> str:
        return self.family if self.period_steps is None else f"{self.family}_p{self.period_steps:g}"

    def draw(self, rng: np.random.Generator) -> dict:
        params = {"level": self.level.draw(rng), "amplitude": self.amplitude.draw(rng)}
        cycles = self.cycles.draw(rng)  # drawn in every case, so both variants consume the stream alike
        params["phase"] = self.phase.draw(rng)
        if self.period_steps is None:
            params["cycles"] = cycles
        else:
            params["period_steps"] = self.period_steps
        return params

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        angle = 2 * math.pi * np.arange(n) / self.period(params, n) + params["phase"]
        return params["level"] + params["amplitude"] * np.sin(angle)

    @staticmethod
    def period(params: dict, n: int) -> float:
        """The period in grid steps."""
        return params["period_steps"] if "period_steps" in params else (n - 1) / params["cycles"]

    def derived(self, params: dict, n: int) -> dict:
        period = self.period(params, n)
        return {"period_steps": period, "cycles_in_series": (n - 1) / period}


@dataclass(frozen=True)
class AR1(Prior):
    """``x(i) = rho * x(i-1) + e(i)``, started from its stationary law: serial dependence.

    The innovations are scaled so that the marginal standard deviation is ``sd`` whatever ``rho``.
    """

    family = "ar"
    level: Distribution = Uniform(-3.0, 3.0)
    rho: Distribution = Uniform(0.9, 0.995)
    sd: float = 1.0

    def draw(self, rng: np.random.Generator) -> dict:
        return {"level": self.level.draw(rng), "rho": self.rho.draw(rng), "sd": self.sd}

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        from scipy.signal import lfilter

        rho, sd = params["rho"], params["sd"]
        before = sd * rng.standard_normal()  # x(-1), from the stationary law
        innovations = rng.standard_normal(n)
        x = lfilter([sd * math.sqrt(1 - rho**2)], [1.0, -rho], innovations, zi=[rho * before])[0]
        return params["level"] + x

    def derived(self, params: dict, n: int) -> dict:
        return {"innovation_sd": params["sd"] * math.sqrt(1 - params["rho"] ** 2)}


@dataclass(frozen=True)
class GaussianProcess(Prior):
    """A Gaussian process with an RBF or Matern-5/2 kernel: smoothness and temporal covariance.

    Sampled with random Fourier features, ``f(u) = sqrt(2/D) * sum_d w_d * cos(omega_d * u / ell + b_d)``:
    a stationary Gaussian process whose covariance approaches the kernel as ``D`` grows, evaluated on the
    whole grid in O(N * D) (an exact draw would factor an N x N matrix, and N reaches 130,000 here). The
    frequencies, phases and weights are the series' innovations. ``length_scale`` is a fraction of the series.
    """

    family = "gp"
    level: Distribution = Uniform(-3.0, 3.0)
    amplitude: Distribution = Uniform(0.5, 2.0)
    length_scale: Distribution = LogUniform(0.02, 0.2)
    kernel: Literal["rbf", "matern52"] = "rbf"
    n_features: int = 1000

    @property
    def name(self) -> str:
        return self.family if self.kernel == "rbf" else f"{self.family}_{self.kernel}"

    def draw(self, rng: np.random.Generator) -> dict:
        return {
            "level": self.level.draw(rng),
            "amplitude": self.amplitude.draw(rng),
            "length_scale": self.length_scale.draw(rng),
            "kernel": self.kernel,
        }

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        d = self.n_features
        # The kernel's spectral law: a standard normal for the RBF kernel, Student's t with 2*nu = 5 degrees of
        # freedom for Matern-5/2 (its spectral density is proportional to (5 / ell**2 + omega**2) ** -3).
        omega = rng.standard_normal(d) if params["kernel"] == "rbf" else rng.standard_t(5, d)
        phase = rng.uniform(0, 2 * math.pi, d)
        weight = rng.standard_normal(d)
        u = grid_position(n)
        f = np.empty(n)
        for start in range(0, n, 8192):  # chunks keep the (chunk x D) matrix small
            block = u[start : start + 8192, None] * (omega / params["length_scale"])[None, :] + phase[None, :]
            f[start : start + 8192] = np.cos(block) @ weight
        return params["level"] + params["amplitude"] * math.sqrt(2 / d) * f

    def derived(self, params: dict, n: int) -> dict:
        return {"length_scale_steps": params["length_scale"] * (n - 1)}


@dataclass(frozen=True)
class LevelShift(Prior):
    """``y = level + shift * 1(i >= c)``: structural change.

    ``where`` places the change point ``c``: in the training range of every split (``"train"``), or inside
    the oldest test window (``"test"``), where it is a shift the oldest split never trained on. ``design.py``
    chooses ``c`` from the kept rows and passes it in ``params["change_point"]``; every series of a dataset
    shares it, with its own ``shift``.
    """

    family = "shift"
    where: Literal["train", "test"] = "train"
    level: Distribution = Uniform(-3.0, 3.0)
    shift: Distribution = SignedUniform(1.0, 3.0)

    @property
    def name(self) -> str:
        return f"{self.family}_{self.where}"

    def draw(self, rng: np.random.Generator) -> dict:
        return {"level": self.level.draw(rng), "shift": self.shift.draw(rng)}

    def signal(self, params: dict, n: int, rng: np.random.Generator) -> np.ndarray:
        return params["level"] + params["shift"] * (np.arange(n) >= params["change_point"])
