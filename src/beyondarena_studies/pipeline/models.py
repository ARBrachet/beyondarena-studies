"""The models of the study: their TabArena wrappers, the environment they need, and their hosted names.

Single-fit models are run by ``single_fit.py`` from their TabArena wrapper class; bagged models by
``bagged.py`` through TabArena's registry. ``hosted_method`` is the model's default config in the
BeyondArena results, used to check a rerun against the benchmark.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass

#: The build of structured-data-models that TabArena's Kumo wrapper pins (``envs/kumo.txt``). It marks the
#: Kumo environment: the main one holds the 0.2.1 release that neuralk-oss (Seldon) requires instead.
KUMO_BUILD = ("structured-data-models", "g98f61289")


def has_distribution(distribution: str, version_part: str = "") -> bool:
    """Whether ``distribution`` is installed with a version that contains ``version_part``."""
    try:
        return version_part in importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False


def current_environment() -> str:
    """The environment this process runs in: "kumo" where TabArena's Kumo build is installed, "main" elsewhere."""
    return "kumo" if has_distribution(*KUMO_BUILD) else "main"


@dataclass(frozen=True)
class ModelSpec:
    """A model of the study and what it needs to run."""

    name: str
    #: The Python environment the model runs in (``envs/<environment>.txt``).
    environment: str
    #: Name of the default config in the hosted BeyondArena results ("": none to compare with).
    hosted_method: str
    #: TabArena wrapper class, for the single-fit models.
    wrapper: tuple[str, str] | None = None
    #: A distribution the model needs, and a text its installed version must contain (empty: any version).
    requires: tuple[str, str] | None = None
    uses_gpu: bool = True
    #: Trained by gradient descent at fit time (as opposed to in-context models, whose fit only stores the
    #: training rows). ``HardwareConfig.deterministic_training`` applies to these.
    trained: bool = False

    def wrapper_class(self) -> type:
        module, class_name = self.wrapper
        return getattr(importlib.import_module(module), class_name)

    def runs_here(self) -> bool:
        """Whether this process is the model's environment and has the model's packages.

        A model runs in its own environment only, even when the other one could import it, so that each
        result comes from the package versions of its environment's lock file.
        """
        if self.environment != current_environment():
            return False
        return self.requires is None or has_distribution(*self.requires)


SINGLE_FIT_MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            "Seldon", "main", "TA-SELDON (default)",
            wrapper=("tabarena.models.seldon.model", "SeldonModel"), requires=("neuralk-oss", "0.3.0"),
        ),
        ModelSpec(
            "Seldon-Mini", "main", "TA-SELDON-MINI (default)",
            wrapper=("tabarena.models.seldon.model", "SeldonMiniModel"), requires=("neuralk-oss", "0.3.0"),
        ),
        ModelSpec(
            "Kumo-Tabular", "kumo", "TA-KUMO-TABULAR (default)",
            wrapper=("tabarena.models.kumo_tabular.model", "KumoTabularModel"), requires=KUMO_BUILD,
        ),
        ModelSpec(
            "Kumo-Tabular-Small", "kumo", "TA-KUMO-TABULAR-SMALL (default)",
            wrapper=("tabarena.models.kumo_tabular.model", "KumoTabularSmallModel"), requires=KUMO_BUILD,
        ),
        ModelSpec(
            "TabICLv2", "main", "TA-TABICLv2 (default)",
            wrapper=("tabarena.models.tabicl.model", "TabICLv2Model"), requires=("tabicl", ""),
        ),
        # A trained model, fit once on the full training split with no validation rows (the wrapper then
        # trains its default schedule), where the benchmark bags 8 fold models: expect higher errors.
        ModelSpec(
            "RealMLP", "main", "TA-REALMLP (default)",
            wrapper=("tabarena.models.realmlp.model", "RealMLPModel"), requires=("pytabkit", ""), trained=True,
        ),
        # Diagnostic baselines. TrainMean predicts the mean of the training targets (AutoGluon's DummyModel, an
        # sklearn DummyRegressor); Linear is TabArena's linear model with its default config. A single fit is
        # the benchmark's refit of either.
        ModelSpec(
            "TrainMean", "main", "", wrapper=("autogluon.core.models", "DummyModel"), uses_gpu=False,
        ),
        ModelSpec(
            "Linear", "main", "",
            wrapper=("tabarena.models.lr.model", "LinearModel"), uses_gpu=False,
        ),
    ]
}  # fmt: skip

BAGGED_MODELS: dict[str, ModelSpec] = {
    "XGBoost": ModelSpec("XGBoost", "main", "XGB (default)", requires=("xgboost-cpu", ""), uses_gpu=False),
    "LightGBM": ModelSpec("LightGBM", "main", "GBM (default)", requires=("lightgbm", ""), uses_gpu=False),
}

ALL_MODELS: dict[str, ModelSpec] = {**SINGLE_FIT_MODELS, **BAGGED_MODELS}
