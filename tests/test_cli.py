from __future__ import annotations

import os
from pathlib import Path

import pytest

from beyondarena_studies import cli

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "time_ablation" / "smoke.toml"


@pytest.mark.parametrize(("step", "handler", "hidden"), [("export", "cmd_export", True), ("run", "cmd_run", False)])
def test_only_cpu_steps_hide_the_gpu(monkeypatch, step, handler, hidden):
    """``run`` fits GPU models after its CPU steps, so it must leave the card visible."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # records the variable, so the test restores it
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(cli, handler, lambda config, args: None)
    cli.main([step, "--config", str(SMOKE)])
    assert (os.environ.get("CUDA_VISIBLE_DEVICES") == "-1") is hidden
