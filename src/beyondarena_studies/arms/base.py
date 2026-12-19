"""What an arm is: one controlled change to the features every model receives.

An arm builds an AutoGluon feature generator (its *stage*) that runs last in TabArena's
model-agnostic preprocessing, after BeyondArena's own encoding. The ``base`` arm builds none: the
models get the benchmark's features unchanged. ``arms/stage.py`` installs the stage; a study defines
its arms (``studies/time_ablation/arms.py``) and ``arms/registry.py`` makes them available by name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Arm(ABC):
    """One change to the preprocessed features, applied the same way to every dataset, model and split."""

    #: One line for ``plan`` and the docs.
    description: str = ""

    @abstractmethod
    def make_stage(self, *, seed: int, log_path: Path | None) -> Any | None:
        """The AutoGluon feature generator that applies the arm, or None to leave the features as they are.

        ``seed`` fixes any randomness of the stage; ``log_path`` (a JSON-lines file) receives one record
        per fit describing what the stage did. The generator may define ``observe_raw(X)``: it is then
        called with the raw training frame before the preprocessing starts, for stages that need the
        raw columns (the datetime columns the encoder is about to replace).
        """


class BaseArm(Arm):
    """The reference arm: the benchmark's own features."""

    description = "nothing changed: the benchmark's own features"

    def make_stage(self, *, seed: int, log_path: Path | None) -> None:
        return None
