from __future__ import annotations

import pytest

from beyondarena_studies.pipeline.gpu import deterministic_kernels, release_cached_memory
from beyondarena_studies.pipeline.models import SINGLE_FIT_MODELS

torch = pytest.importorskip("torch")


def test_deterministic_kernels_apply_inside_the_block_and_restore_after():
    before = torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark
    with deterministic_kernels(True):
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark) == before


def test_disabled_block_changes_nothing():
    before = torch.are_deterministic_algorithms_enabled()
    with deterministic_kernels(False):
        assert torch.are_deterministic_algorithms_enabled() == before


def test_only_trained_models_are_marked_trained():
    assert [name for name, spec in SINGLE_FIT_MODELS.items() if spec.trained] == ["RealMLP"]


def test_release_cached_memory_empties_the_pinned_host_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("gpu"))
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: calls.append("host"), raising=False)
    release_cached_memory()
    assert calls == ["gpu", "host"]


def test_tabicl_offload_fraction_overrides_the_wrapper_setting(monkeypatch):
    base = pytest.importorskip("tabicl._sklearn.base")
    from tabicl import TabICLRegressor

    from beyondarena_studies.pipeline.gpu import limit_tabicl_host_memory

    monkeypatch.setattr(
        base.TabICLBaseEstimator, "_build_inference_config", base.TabICLBaseEstimator._build_inference_config
    )
    limit_tabicl_host_memory(0.4)
    limit_tabicl_host_memory(0.4)  # applying it twice wraps the library method once
    model = TabICLRegressor(device="cpu", inference_config=dict(COL_CONFIG=dict(cpu_safety_factor=0.75)))
    model.device_ = torch.device("cpu")
    model._build_inference_config()
    assert model.inference_config_.COL_CONFIG.cpu_safety_factor == 0.4
    with pytest.raises(ValueError):
        limit_tabicl_host_memory(1.5)
