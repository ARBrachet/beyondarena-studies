"""The BeyondArena tasks, as the benchmark runs them.

The tasks come from the ``TabArena/BeyondArena`` Data Foundry release on Hugging Face. ``prepare`` (and
``load``, for a task not prepared yet) downloads each dataset of the study and converts it into a local
TabArena task, through TabArena's ``TaskMetadataCollection.materialize``; a task already on disk is not
downloaded again. Each outer split is a fixed set of row indices shipped with the task, so every
arm, model and seed sees exactly the same training and test rows. Datasets are named as in the
release (``kick-57821d387256``).
"""

from __future__ import annotations

from typing import Any

from beyondarena_studies.data.task import LoadedTask, TaskSource, loaded_task

#: TabArena's task subsets that hold BeyondArena's tasks (all of them).
BEYONDARENA_SUBSET = ["core2k", "temporal"]


class BeyondArenaSource(TaskSource):
    """The tasks of the BeyondArena release, by their Data Foundry names."""

    @staticmethod
    def _materialized(datasets: list[str]) -> dict[str, Any]:
        """The release's task metadata of ``datasets``, with each task downloaded and converted locally."""
        from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection

        collection = TaskMetadataCollection.from_preset("BeyondArena").subset_tasks(dataset_names=list(datasets))
        by_dataset = collection.materialize().task_metadata_by_dataset()
        missing = set(datasets) - set(by_dataset)
        if missing:
            raise ValueError(f"not in the BeyondArena release: {sorted(missing)}")
        return by_dataset

    def prepare(self, datasets: list[str]) -> None:
        self._materialized(datasets)

    def load(self, dataset: str) -> LoadedTask:
        from tabarena.legacy.benchmark.task.spec import task_spec_from_task_id_str

        metadata = self._materialized([dataset])[dataset]
        spec = task_spec_from_task_id_str(metadata.task_id_str).with_task_metadata(metadata)
        return loaded_task(dataset, spec)

    def bagged_jobs(self, datasets: list[str]) -> tuple[Any, dict]:
        from tabarena.contexts import BeyondArenaContext

        return BeyondArenaContext(), {"subset": BEYONDARENA_SUBSET, "build_kwargs": {"dataset_names": datasets}}
