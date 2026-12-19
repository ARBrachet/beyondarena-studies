"""Bagged protocol: the benchmark's own run of a model's default config, under an arm.

The trees (XGBoost, LightGBM) are cheap enough to run exactly as BeyondArena does: TabArena's
``BeyondArenaExperimentBundle`` with the default config only, the benchmark's inner validation
folds (time-ordered on a temporal task), a bag of fold models and the refit on all training rows,
through ``BeyondArenaContext.build_and_run_jobs`` on the tasks of the configuration's data source.
The arm's stage is added to the preprocessing for the duration of the run (``arms/stage.py``), which
requires the jobs to run in this process (``debug_mode=True``).

Layout: one TabArena experiment folder per arm, ``<bagged_dir>/<arm>/``, whose
``data/<method>/<task>/<split>/results.pkl`` files ``analysis/results.py`` reads.

Only the benchmark seed is run: the bagged protocol fixes its own seeds.
"""

from __future__ import annotations

from collections.abc import Iterable

from beyondarena_studies.config import BENCHMARK_SEED, ExperimentConfig
from beyondarena_studies.pipeline.models import BAGGED_MODELS
from beyondarena_studies.util import log


def run_bagged(
    config: ExperimentConfig,
    models: Iterable[str] | None = None,
    arms: Iterable[str] | None = None,
    *,
    hide_gpu_for_cpu_models: bool = True,
) -> None:
    """Run the bagged models on every dataset and split of the study, one arm after the other.

    TabArena skips the (method, task, split) results that already exist, so a stopped run resumes.
    ``hide_gpu_for_cpu_models`` hides the card from this process when no bagged model uses it; pass
    False when the same process fits GPU models afterwards, since a hidden card stays hidden.
    """
    models = list(models or config.bagged_models)
    unknown = set(models) - set(BAGGED_MODELS)
    if unknown:
        raise ValueError(f"unknown bagged models {sorted(unknown)}; known: {sorted(BAGGED_MODELS)}")
    if not models:
        return
    if set(config.seeds) != {BENCHMARK_SEED}:
        log(f"bagged models run with the benchmark seed {BENCHMARK_SEED} only; the other seeds are single-fit only")

    from beyondarena_studies.pipeline.gpu import hide_gpu

    cpu_only = config.hardware.num_gpus == 0 or all(not BAGGED_MODELS[m].uses_gpu for m in models)
    if hide_gpu_for_cpu_models and cpu_only:
        hide_gpu()  # keeps torch (text embeddings, warm-up) off a card that a single-fit job may be using

    from tabarena.legacy.benchmark.experiment import BeyondArenaExperimentBundle

    from beyondarena_studies.arms.registry import get_arm
    from beyondarena_studies.arms.stage import use_arm

    bundle = BeyondArenaExperimentBundle(
        models=[(name, 0) for name in models],  # 0 random configs: the default config only
        model_artifacts_base_path=str(config.output_dir / "tmp" / "bagged_artifacts"),
    )
    uses_gpu = any(BAGGED_MODELS[m].uses_gpu for m in models)
    experiments = bundle.build_experiments(
        num_cpus=config.hardware.num_cpus, num_gpus=config.hardware.num_gpus if uses_gpu else 0
    )
    source = config.task_source()
    for arm in arms or config.arms:
        datasets = [d for d in config.datasets if config.arm_applies(arm, d)]
        context, scope = source.bagged_jobs(datasets)
        build_kwargs = {**scope.pop("build_kwargs", {}), "split_indices": [str(s) for s in config.splits]}
        log(f"bagged {','.join(models)} arm {arm}: {len(datasets)} datasets x {len(config.splits)} splits")
        log_path = config.logs_dir / f"columns_bagged_{arm}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with use_arm(get_arm(arm), log_path=log_path):
            context.build_and_run_jobs(
                experiments,
                expname=str(config.bagged_dir / arm),
                build_kwargs=build_kwargs,
                **scope,
                register=False,
                debug_mode=True,
            )
        log(f"bagged arm {arm} done")
