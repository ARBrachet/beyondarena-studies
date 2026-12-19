from __future__ import annotations

import importlib.metadata

from beyondarena_studies.pipeline import models


def fake_versions(monkeypatch, versions: dict[str, str]) -> None:
    def version(name: str) -> str:
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(models.importlib.metadata, "version", version)


def test_a_model_runs_in_its_own_environment_only(monkeypatch):
    # The Kumo environment can import pytabkit too, but RealMLP's results come from the main one.
    fake_versions(monkeypatch, {"pytabkit": "1.8.0", "structured-data-models": "0.2.2.dev1+g98f61289"})
    assert models.current_environment() == "kumo"
    assert models.SINGLE_FIT_MODELS["Kumo-Tabular"].runs_here()
    assert not models.SINGLE_FIT_MODELS["RealMLP"].runs_here()

    fake_versions(monkeypatch, {"pytabkit": "1.8.0", "structured-data-models": "0.2.1"})
    assert models.current_environment() == "main"
    assert models.SINGLE_FIT_MODELS["RealMLP"].runs_here()
    assert not models.SINGLE_FIT_MODELS["Kumo-Tabular"].runs_here()


def test_a_model_needs_its_packages(monkeypatch):
    fake_versions(monkeypatch, {"neuralk-oss": "0.2.0"})
    assert not models.SINGLE_FIT_MODELS["Seldon"].runs_here()  # the wrapper needs 0.3.0
    assert models.SINGLE_FIT_MODELS["TrainMean"].runs_here()  # no package beyond the environment's
