"""Single-fit protocol: one fit of a model's TabArena wrapper per (dataset, arm, split, seed).

The model gets the full outer training split of the exported feature table (``features.py``) as its
training rows, or its context for the in-context models, and predicts the test rows. It runs with its
default config and TabArena's model-specific preprocessing, which is the benchmark's refit model
(``refit_folds``) without the eight fold models of the bag, which only serve validation predictions.

For the in-context models (Seldon, Kumo, TabICLv2) the fit gets what the benchmark's refit model gets:
the same training and test rows, the same preprocessed values, seed and config, and with
``shuffle_features`` the same column order (``report --hosted`` compares the errors). Without
``shuffle_features`` the columns keep the dataset's order, and Seldon's error depends on it (up to 34%
on one sberbank split). RealMLP is a trained model: one fit with no validation rows trains the
default schedule without early stopping, where the benchmark bags eight models, so expect its errors
to sit above the hosted ones (12% in a run of the study) and compare its arms with each other only.

Layout: ``<single_fit_dir>/<model>/<dataset>/<arm>/<split>_seed<k>.json`` holds the scores and
timings, and the ``.npy`` next to it the test predictions. Failed cells are appended to
``<single_fit_dir>/failures.jsonl`` and not retried unless asked.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from beyondarena_studies.config import BENCHMARK_SEED, ExperimentConfig, HardwareConfig, Split
from beyondarena_studies.pipeline.features import FeatureTable, load_features
from beyondarena_studies.pipeline.models import SINGLE_FIT_MODELS, ModelSpec
from beyondarena_studies.util import append_jsonl, log, read_jsonl


@dataclass(frozen=True)
class Cell:
    """One fit: a model on one split of one dataset under one arm, with one seed."""

    model: str
    dataset: str
    arm: str
    split: Split
    seed: int

    def describe(self) -> str:
        return f"{self.model} {self.dataset} {self.arm} {self.split} seed{self.seed}"

    def as_record(self) -> dict:
        record = asdict(self)
        record["split"] = str(self.split)
        return record


def result_path(single_fit_dir: Path, cell: Cell) -> Path:
    return single_fit_dir / cell.model / cell.dataset / cell.arm / f"{cell.split}_seed{cell.seed}.json"


def failures_path(single_fit_dir: Path) -> Path:
    return single_fit_dir / "failures.jsonl"


def model_hyperparameters(spec: ModelSpec, seed: int, hardware: HardwareConfig) -> dict:
    """The model's default config as the benchmark runs it, plus the configured memory settings."""
    from tabarena.legacy.benchmark.preprocessing import TabArenaModelSpecificPreprocessing

    # The benchmark leaves each wrapper's random_state at its default; another seed sets it.
    hyperparameters = TabArenaModelSpecificPreprocessing.add_to_hyperparameters(
        {} if seed == BENCHMARK_SEED else {"random_state": seed}
    )
    if spec.name.startswith("Kumo") and hardware.kumo_one_member_at_a_time:
        # The library sizes its fit batches from the card's free memory, not from the torch cap.
        # One member at a time changes memory only, not the predictions.
        hyperparameters["estimator_batch_size"] = 1
    if spec.name.startswith("Kumo") and not hardware.kumo_kv_cache:
        hyperparameters["cache_context"] = False
    if hardware.autogluon_memory_ratio is not None:
        hyperparameters["ag.max_memory_usage_ratio"] = hardware.autogluon_memory_ratio
    return hyperparameters


def train_classes(y: np.ndarray) -> np.ndarray:
    """The classes of the training rows, sorted; the model sees them as 0 to k - 1."""
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("the training rows hold a single class")
    return classes


def score(table: FeatureTable, predictions: np.ndarray, classes: np.ndarray | None) -> tuple[str, float]:
    """The benchmark's metric error: RMSE for regression, 1 - ROC AUC for binary classification, log
    loss for multiclass.

    For multiclass, ``predictions`` holds one probability column per training class. A test row of a
    class the training rows never had gets probability 0 for it, clipped by sklearn's ``log_loss``.
    """
    from sklearn.metrics import log_loss, roc_auc_score

    if table.is_regression:
        y_test = table.y_test.astype(float)
        return "rmse", float(np.sqrt(np.mean((y_test - predictions) ** 2)))
    if len(classes) == 2:
        return "roc_auc", 1.0 - float(roc_auc_score((table.y_test == classes[1]).astype(int), predictions))
    labels = np.union1d(classes, table.y_test)
    proba = np.zeros((len(predictions), len(labels)))
    proba[:, np.searchsorted(labels, classes)] = predictions
    return "log_loss", float(log_loss(table.y_test, proba, labels=labels))


def fit_and_score(
    spec: ModelSpec, table: FeatureTable, *, seed: int, hardware: HardwareConfig, work_dir: Path
) -> tuple[dict, np.ndarray]:
    """Fit one model on the table's training rows and score its test predictions.

    Returns the result record and the test predictions (the positive-class probability for binary, one
    column per training class for multiclass).
    """
    import pandas as pd
    import torch

    from beyondarena_studies.pipeline.gpu import deterministic_kernels

    use_gpu = spec.uses_gpu and hardware.num_gpus > 0 and torch.cuda.is_available()
    deterministic = spec.trained and use_gpu and hardware.deterministic_training
    if table.is_regression:
        classes = None
        y_fit = pd.Series(table.y_train.astype(float))
    else:
        classes = train_classes(table.y_train)
        y_fit = pd.Series(np.searchsorted(classes, table.y_train))
    problem_type = "regression" if table.is_regression else "binary" if len(classes) == 2 else "multiclass"
    eval_metric = {"regression": "root_mean_squared_error", "binary": "roc_auc", "multiclass": "log_loss"}

    hyperparameters = model_hyperparameters(spec, seed, hardware)
    model = spec.wrapper_class()(
        path=str(work_dir / spec.name) + os.sep,
        name=spec.name,
        problem_type=problem_type,
        eval_metric=eval_metric[problem_type],
        hyperparameters=hyperparameters,
    )
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    with deterministic_kernels(deterministic):
        t0 = time.time()
        model.fit(X=table.X_train, y=y_fit, num_cpus=hardware.num_cpus, num_gpus=hardware.num_gpus if use_gpu else 0)
        t1 = time.time()
        if table.is_regression:
            predictions = np.asarray(model.predict(table.X_test), dtype=float)
        else:
            predictions = np.asarray(model.predict_proba(table.X_test))
            if problem_type == "binary" and predictions.ndim == 2:
                predictions = predictions[:, 1]
        t2 = time.time()

    metric, metric_error = score(table, predictions, classes)
    record = {
        "metric": metric,
        "metric_error": metric_error,
        "n_train": len(table.X_train),
        "n_test": len(table.X_test),
        "n_features": table.X_train.shape[1],
        "fit_s": round(t1 - t0, 1),
        "predict_s": round(t2 - t1, 1),
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_gpu else None,
        "device": "cuda" if use_gpu else "cpu",
        "deterministic_kernels": deterministic,
        # Settings beyond the wrapper's defaults (memory settings, a non-benchmark seed).
        "hyperparameters": {k: v for k, v in hyperparameters.items() if isinstance(v, (bool, int, float, str))},
    }
    if spec.name in ("Seldon", "Seldon-Mini"):
        # Applied by patching the library (gpu.limit_seldon_memory), so not among the hyperparameters.
        record["seldon_low_memory"] = hardware.seldon_low_memory
    if spec.name == "TabICLv2":
        # Also applied by patching the library (gpu.limit_tabicl_host_memory); None is the wrapper's 0.75.
        record["tabicl_cpu_offload_fraction"] = hardware.tabicl_cpu_offload_fraction
    return record, predictions


def is_out_of_memory(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def planned_cells(
    config: ExperimentConfig,
    models: Iterable[str],
    *,
    datasets: Iterable[str] | None = None,
    arms: Iterable[str] | None = None,
) -> list[Cell]:
    """The single-fit cells of the study, in run order: model, then dataset, arm, split, seed.

    ``datasets`` and ``arms`` restrict the cells to a subset of the config's and set their order.
    """
    datasets, arms = list(datasets or config.datasets), list(arms or config.arms)
    unknown = (set(datasets) - set(config.datasets)) | (set(arms) - set(config.arms))
    if unknown:
        raise ValueError(f"not in the configuration: {sorted(unknown)}")
    return [
        Cell(model, dataset, arm, split, seed)
        for model in models
        for dataset in datasets
        for arm in arms
        if config.arm_applies(arm, dataset) and config.model_runs_arm(model, arm)
        for split in config.splits
        for seed in config.seeds
    ]


def model_cells(config: ExperimentConfig, model: str) -> list[Cell]:
    """Every cell of ``model`` in the study, for ``plan`` and the report's coverage.

    A single-fit model has a cell per seed; a bagged model runs the benchmark seed only (``bagged.py``),
    so its cells are those of one seed, recorded as ``BENCHMARK_SEED`` as ``collect`` records its results.
    """
    cells = planned_cells(config, [model])
    if model in config.bagged_models:
        cells = list(dict.fromkeys(replace(c, seed=BENCHMARK_SEED) for c in cells))
    return cells


def setup_gpu(hardware: HardwareConfig, models: Iterable[str]) -> None:
    """Hide the card or apply the memory limits, once per process, before any model is built."""
    from beyondarena_studies.pipeline.gpu import allow_deterministic_cublas, apply_gpu_limits, hide_gpu

    if hardware.num_gpus == 0:
        hide_gpu()
        return
    if hardware.deterministic_training and any(SINGLE_FIT_MODELS[m].trained for m in models):
        allow_deterministic_cublas()
    apply_gpu_limits(hardware)


def run_single_fits(
    config: ExperimentConfig,
    models: Iterable[str] | None = None,
    *,
    retry_failed: bool = False,
    datasets: Iterable[str] | None = None,
    arms: Iterable[str] | None = None,
) -> None:
    """Run every missing single-fit cell of the study, one at a time.

    ``datasets`` and ``arms`` restrict the run to a subset of the config's, in the order given.

    A cell is skipped when its result exists, when a ``[[skip]]`` rule names it, when its feature table
    was not exported, or when it failed before (unless ``retry_failed``). Each model runs in its own
    environment only (``ModelSpec.runs_here``); the other environment's models are left for it.
    """
    models = list(models or config.single_fit_models)
    unknown = set(models) - set(SINGLE_FIT_MODELS)
    if unknown:
        raise ValueError(f"unknown single-fit models {sorted(unknown)}; known: {sorted(SINGLE_FIT_MODELS)}")
    runnable = []
    for name in models:
        spec = SINGLE_FIT_MODELS[name]
        if spec.runs_here():
            runnable.append(name)
        else:
            log(f"{name}: runs in the '{spec.environment}' environment, not this one")
    if not runnable:
        return

    setup_gpu(config.hardware, runnable)
    from beyondarena_studies.pipeline.gpu import release_cached_memory

    out_dir = config.single_fit_dir
    failed_before = {
        (r["model"], r["dataset"], r["arm"], r["split"], r["seed"]) for r in read_jsonl(failures_path(out_dir))
    }
    work_dir = config.output_dir / "tmp" / "single_fit"
    done = skipped = failed = 0
    for cell in planned_cells(config, runnable, datasets=datasets, arms=arms):
        path = result_path(out_dir, cell)
        if path.exists():
            continue
        reason = config.skip_reason(cell.model, cell.dataset, cell.arm, cell.split)
        if reason:
            skipped += 1
            continue
        key = (cell.model, cell.dataset, cell.arm, str(cell.split), cell.seed)
        if key in failed_before and not retry_failed:
            skipped += 1
            continue
        table = load_features(config.features_dir, cell.dataset, cell.arm, cell.split)
        if table is None:
            log(f"{cell.describe()}: no feature table, run the `export` step first")
            continue

        log(f"{cell.describe()} start")
        try:
            record, predictions = fit_and_score(
                SINGLE_FIT_MODELS[cell.model], table, seed=cell.seed, hardware=config.hardware, work_dir=work_dir
            )
        except Exception as exc:  # one failed cell must not stop the queue
            oom = is_out_of_memory(exc)
            failed += 1
            log(f"{cell.describe()} FAILED{' (out of memory)' if oom else ''}: {type(exc).__name__}: {str(exc)[:300]}")
            if not oom:
                traceback.print_exc()
            append_jsonl(
                failures_path(out_dir),
                {**cell.as_record(), "out_of_memory": oom, "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                 "time": time.strftime("%Y-%m-%d %H:%M:%S")},
            )  # fmt: skip
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".npy"), predictions)
            path.write_text(json.dumps({**cell.as_record(), "protocol": "single_fit", **record}, indent=1))
            done += 1
            log(f"{cell.describe()} done: {record['metric']} error {record['metric_error']:.4f}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            release_cached_memory()
    log(f"single fits: {done} done, {failed} failed, {skipped} skipped")
