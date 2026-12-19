"""Installing an arm's stage in TabArena's preprocessing. Needs TabArena (either environment)."""

from __future__ import annotations

import pytest

pytest.importorskip("tabarena")

from tabarena.legacy.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing  # noqa: E402

from beyondarena_studies.arms.registry import ARMS, get_arm  # noqa: E402
from beyondarena_studies.arms.stage import use_arm  # noqa: E402


def test_base_arm_leaves_the_preprocessing_untouched():
    before = TabArenaModelAgnosticPreprocessing.__init__
    with use_arm(get_arm("base")):
        assert TabArenaModelAgnosticPreprocessing.__init__ is before


def test_arm_is_installed_inside_the_block_only():
    before = TabArenaModelAgnosticPreprocessing.__init__
    with use_arm(get_arm("no_both")):
        assert TabArenaModelAgnosticPreprocessing.__init__ is not before
    assert TabArenaModelAgnosticPreprocessing.__init__ is before


def test_registry_holds_base_and_the_time_arms():
    assert {"base", "no_orig", "no_added", "no_both", "shuffle", "no_time"} <= set(ARMS)
    with pytest.raises(ValueError, match="unknown arm"):
        get_arm("nope")
