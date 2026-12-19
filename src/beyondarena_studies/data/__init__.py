"""Data sources: where the tasks of a configuration come from (``task.py`` defines the interface)."""

from __future__ import annotations

from pathlib import Path

from beyondarena_studies.data.task import LoadedTask, TaskSource

SOURCES = ("beyondarena", "synthetic")


def get_source(name: str, output_dir: Path) -> TaskSource:
    """The data source a configuration names. Synthetic tasks are built into ``<output_dir>/tasks``."""
    if name == "beyondarena":
        from beyondarena_studies.data.beyondarena import BeyondArenaSource

        return BeyondArenaSource()
    if name == "synthetic":
        from beyondarena_studies.data.synthetic import SyntheticSource

        return SyntheticSource(output_dir / "tasks")
    raise ValueError(f"unknown data source {name!r}; known: {SOURCES}")


__all__ = ["SOURCES", "LoadedTask", "TaskSource", "get_source"]
