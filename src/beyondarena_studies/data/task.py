"""A task as the pipeline uses it, and the interface every data source implements.

A *data source* turns the dataset names of a configuration into TabArena tasks: the BeyondArena
release (``beyondarena.py``) or the synthetic datasets of this repository (``synthetic.py``). Both give
TabArena tasks with their outer splits and their validation metadata (time, group and stratification
columns), so the rest of the pipeline treats them the same way.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import pandas as pd

from beyondarena_studies.config import Split


@dataclass
class LoadedTask:
    """A TabArena task with what the preprocessing and the scoring need."""

    dataset: str
    spec: Any  # tabarena TaskSpec (a UserTask for both sources)
    task: Any  # tabarena TaskWrapper
    validation_metadata: Any  # time/group/stratification columns that drive the inner validation folds

    @property
    def problem_type(self) -> str:
        return self.task.problem_type

    @property
    def eval_metric(self) -> str:
        return self.task.eval_metric

    def train_test(self, split: Split) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """Raw ``X_train, y_train, X_test, y_test`` of one outer split."""
        return self.task.get_train_test_split(fold=split.fold, repeat=split.repeat)

    def split_seed(self, split: Split) -> int:
        """The split's index, which the benchmark's runner uses as the seed of its column shuffle."""
        return self.task.get_split_idx(fold=split.fold, repeat=split.repeat)

    def text_cache(self) -> AbstractContextManager:
        """Use the task's cached text embeddings while preprocessing (a no-op for tasks without text).

        Mode ``auto`` loads the embeddings bundled with the task, and computes them only if there are
        none (in BeyondArena, coffee_rating is a text task with bundled embeddings; computing them
        needs the Qwen3-Embedding-8B encoder and a large GPU).
        """
        if not self.task.has_text:
            return nullcontext()
        from tabarena.legacy.benchmark.preprocessing.text_cache import text_cache_key, use_text_cache_for_task

        return use_text_cache_for_task(text_cache_key(self.spec), has_text=True, mode="auto")


def loaded_task(dataset: str, spec: Any) -> LoadedTask:
    task = spec.load()
    return LoadedTask(dataset=dataset, spec=spec, task=task, validation_metadata=task.get_validation_metadata())


class TaskSource(ABC):
    """Where the tasks of a configuration come from."""

    @abstractmethod
    def load(self, dataset: str) -> LoadedTask:
        """One task, by the name the configuration uses."""

    def prepare(self, datasets: list[str]) -> None:  # noqa: B027 - optional, empty on purpose
        """Build or download the tasks ahead of the run (optional)."""

    @abstractmethod
    def bagged_jobs(self, datasets: list[str]) -> tuple[Any, dict]:
        """The TabArena arena context that runs bagged experiments on ``datasets``, and the extra keyword
        arguments of its ``build_and_run_jobs`` that select them."""
