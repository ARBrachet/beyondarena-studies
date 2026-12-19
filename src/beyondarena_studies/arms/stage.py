"""Install an arm's stage at the end of TabArena's model-agnostic preprocessing.

Applying an arm inside the preprocessing, and not to the raw dataset, matters for two reasons:

* The outer split and the inner validation folds stay those of the benchmark. TabArena reads the raw
  columns (the time column of a temporal task, the group column of a grouped one) to build the inner
  folds before the preprocessing runs (``AGWrapper._apply_validation_splits`` runs before
  ``_apply_feature_generator`` in TabArena's ``exec_models/autogluon.py``), so a stage that removes
  an encoded column cannot change them.
* Every model sees the same columns, whatever its own model-specific preprocessing does next.

The stage is installed by patching ``TabArenaModelAgnosticPreprocessing`` for the duration of a
``with use_arm(...)`` block, in this process only. Bagged runs therefore fit in this process
(TabArena's ``debug_mode``), which ``pipeline/bagged.py`` does.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from beyondarena_studies.arms.base import Arm


@contextmanager
def use_arm(arm: Arm, *, seed: int = 0, log_path: Path | None = None) -> Iterator[None]:
    """Append ``arm``'s stage to every ``TabArenaModelAgnosticPreprocessing`` built inside the block.

    Each preprocessing object gets its own stage (one per fit, as AutoGluon builds one per model).
    An arm without a stage leaves the preprocessing untouched.
    """
    from tabarena.legacy.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing as Preprocessing

    if arm.make_stage(seed=seed, log_path=log_path) is None:
        yield
        return

    original_init = Preprocessing.__init__
    original_fit_transform = Preprocessing.fit_transform

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._arm_stage = arm.make_stage(seed=seed, log_path=log_path)
        self.generators.append([self._arm_stage])

    def fit_transform(self, X, *args, **kwargs):
        if hasattr(self._arm_stage, "observe_raw"):
            self._arm_stage.observe_raw(X)
        return original_fit_transform(self, X, *args, **kwargs)

    Preprocessing.__init__ = __init__
    Preprocessing.fit_transform = fit_transform
    try:
        yield
    finally:
        Preprocessing.__init__ = original_init
        Preprocessing.fit_transform = original_fit_transform
