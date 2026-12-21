"""Experiment configuration: what to run, with which limits, and where to write.

A configuration is a TOML file (see ``configs/``). Everything a run depends on is in it, so two runs
with the same file and the same environments (``envs/*.lock.txt``) do the same work.
"""

from __future__ import annotations

import fnmatch
import glob
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from beyondarena_studies.arms.registry import ARMS

#: The keys a configuration may hold; any other key is a typo and is refused.
CONFIG_KEYS = frozenset(
    {"name", "source", "output_dir", "datasets", "splits", "arms", "single_fit_models", "bagged_models", "seeds",
     "hardware", "skip", "arm_datasets", "model_arms", "shuffle_features"}
)  # fmt: skip

#: The model seed of the BeyondArena benchmark. With it, each wrapper runs with its default ``random_state``.
BENCHMARK_SEED = 0


@dataclass(frozen=True, order=True)
class Split:
    """One outer train/test split of a task, written ``r<repeat>f<fold>`` (``r0f0`` is the first)."""

    repeat: int
    fold: int

    @classmethod
    def parse(cls, text: str) -> Split:
        if not (text.startswith("r") and "f" in text):
            raise ValueError(f"split {text!r} is not of the form r<repeat>f<fold>")
        repeat, fold = text[1:].split("f", 1)
        return cls(int(repeat), int(fold))

    def __str__(self) -> str:
        return f"r{self.repeat}f{self.fold}"


@dataclass(frozen=True)
class HardwareConfig:
    """Resources per job and the memory limits that keep a job inside a small machine.

    The memory limits default to off; ``configs/time_ablation/study.toml`` shows values for a 24 GB and an
    8 GB GPU. An unknown key is refused.
    """

    num_cpus: int = 8
    num_gpus: int = 1
    #: Cap torch's caching allocator at this fraction of the card (None: no cap).
    gpu_memory_fraction: float | None = None
    #: Seldon: run ensemble members one at a time and apply the two limits below.
    seldon_low_memory: bool = False
    seldon_query_chunk: int | None = None
    seldon_cache_gb: float | None = None
    #: Kumo: fit one ensemble member at a time (``estimator_batch_size=1``).
    kumo_one_member_at_a_time: bool = False
    #: Kumo: keep the ensemble's attention key/value cache of the training rows after fit (the wrapper's
    #: default). It sits in pinned host RAM, about 10 GB on sberbank. False keeps only the training rows
    #: and runs them through the network at predict (``cache_context=False``): the wrapper documents the
    #: same predictions up to floating-point rounding.
    kumo_kv_cache: bool = True
    #: TabICLv2: the share of free RAM its column embeddings may take when offloaded from the GPU; past it
    #: they go to files on disk, in the same dtype, so predictions do not change (None: the TabArena
    #: wrapper's 0.75, which on a 47 GB machine left too little RAM and the process thrashed).
    tabicl_cpu_offload_fraction: float | None = None
    #: AutoGluon's ``ag.max_memory_usage_ratio`` for the single-fit models (None: AutoGluon's default, 1.0).
    autogluon_memory_ratio: float | None = None
    #: Trained models (RealMLP): use deterministic CUDA kernels, so that the same settings give the same
    #: result on the same GPU model. Without them a GPU fit of RealMLP is not repeatable (fits of one
    #: mercedes split with the same seed gave RMSE 8.79 to 9.68). In-context models are not affected.
    deterministic_training: bool = True


@dataclass(frozen=True)
class SkipRule:
    """A cell not to run, with the reason. An empty ``arms`` or ``splits`` matches all of them."""

    model: str
    dataset: str
    reason: str
    arms: tuple[str, ...] = ()
    splits: tuple[str, ...] = ()

    def matches(self, model: str, dataset: str, arm: str, split: Split) -> bool:
        return (
            model == self.model
            and dataset == self.dataset
            and (not self.arms or arm in self.arms)
            and (not self.splits or str(split) in self.splits)
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """A whole study: the grid of (model, dataset, arm, split, seed) cells and how to run it."""

    name: str
    output_dir: Path
    #: Where the datasets come from: "beyondarena" (the release) or "synthetic" (``data/synthetic.py``).
    source: str
    datasets: tuple[str, ...]
    splits: tuple[Split, ...]
    arms: tuple[str, ...]
    single_fit_models: tuple[str, ...]
    bagged_models: tuple[str, ...]
    seeds: tuple[int, ...] = (BENCHMARK_SEED,)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    skip: tuple[SkipRule, ...] = ()
    #: Arms run on some datasets only (``no_time`` equals ``no_both`` where a dataset has no proxy column).
    arm_datasets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: Models that run some of the arms only (a model not listed runs every arm).
    model_arms: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: Give the single-fit models their columns in the benchmark's order (``pipeline/features.py``). The
    #: bagged models always run the benchmark's runner, which shuffles. False keeps the dataset's order,
    #: as the runs made before the setting existed.
    shuffle_features: bool = True

    # Where each step writes, under ``output_dir``.
    @property
    def features_dir(self) -> Path:
        return self.output_dir / "features"

    @property
    def single_fit_dir(self) -> Path:
        return self.output_dir / "single_fit"

    @property
    def bagged_dir(self) -> Path:
        return self.output_dir / "bagged"

    @property
    def logs_dir(self) -> Path:
        return self.output_dir / "logs"

    def task_source(self):
        """The data source of the configuration (``data/``)."""
        from beyondarena_studies.data import get_source

        return get_source(self.source, self.output_dir)

    def arm_applies(self, arm: str, dataset: str) -> bool:
        """Whether ``arm`` is part of the study on ``dataset``."""
        return arm not in self.arm_datasets or dataset in self.arm_datasets[arm]

    def model_runs_arm(self, model: str, arm: str) -> bool:
        """Whether ``model`` runs ``arm`` (``[model_arms]``)."""
        return model not in self.model_arms or arm in self.model_arms[model]

    def skip_reason(self, model: str, dataset: str, arm: str, split: Split) -> str | None:
        """The reason a cell is skipped, or None if it runs."""
        for rule in self.skip:
            if rule.matches(model, dataset, arm, split):
                return rule.reason
        return None


def expand_datasets(patterns: list[str], source: str) -> tuple[str, ...]:
    """The dataset names of a configuration, with shell-style patterns (``tp_*_tiny_*``) expanded against the
    registered synthetic datasets, each pattern's matches sorted, duplicates dropped.

    Only a synthetic source has patterns: its names can end in a hash of their definition.
    """
    if not any(glob.has_magic(p) for p in patterns):
        return tuple(patterns)
    if source != "synthetic":
        raise ValueError("dataset name patterns work for source = 'synthetic' only")
    from beyondarena_studies.data.synthetic import discover_generators

    registered = sorted(discover_generators())
    names: list[str] = []
    for pattern in patterns:
        matches = fnmatch.filter(registered, pattern) if glob.has_magic(pattern) else [pattern]
        if not matches:
            raise ValueError(f"no synthetic dataset matches {pattern!r}")
        names += [m for m in matches if m not in names]
    return tuple(names)


def load_config(path: str | Path, *, root: str | Path | None = None) -> ExperimentConfig:
    """Read a TOML configuration. A relative ``output_dir`` is resolved against ``root`` (default: cwd)."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown_keys = set(raw) - CONFIG_KEYS
    if unknown_keys:
        raise ValueError(f"unknown configuration keys {sorted(unknown_keys)}; known: {sorted(CONFIG_KEYS)}")

    from beyondarena_studies.data import SOURCES

    source = raw.get("source", "beyondarena")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; known: {SOURCES}")
    unknown_arms = set(raw["arms"]) - set(ARMS)
    if unknown_arms:
        raise ValueError(f"unknown arms {sorted(unknown_arms)}; known: {sorted(ARMS)}")
    if "base" not in raw["arms"]:
        raise ValueError("the arms must include 'base', the reference every other arm is compared with")

    model_arms = {model: tuple(arms) for model, arms in raw.get("model_arms", {}).items()}
    for model, arms in model_arms.items():
        if "base" not in arms or set(arms) - set(raw["arms"]):
            raise ValueError(f"[model_arms] {model}: the arms must include 'base' and be among {raw['arms']}")

    output_dir = Path(raw["output_dir"])
    if not output_dir.is_absolute():
        output_dir = Path(root or Path.cwd()) / output_dir

    return ExperimentConfig(
        name=raw["name"],
        output_dir=output_dir,
        source=source,
        datasets=expand_datasets(raw["datasets"], source),
        splits=tuple(Split.parse(s) for s in raw["splits"]),
        arms=tuple(raw["arms"]),
        single_fit_models=tuple(raw.get("single_fit_models", [])),
        bagged_models=tuple(raw.get("bagged_models", [])),
        seeds=tuple(raw.get("seeds", [BENCHMARK_SEED])),
        hardware=HardwareConfig(**raw.get("hardware", {})),
        skip=tuple(
            SkipRule(
                model=r["model"],
                dataset=r["dataset"],
                reason=r["reason"],
                arms=tuple(r.get("arms", ())),
                splits=tuple(r.get("splits", ())),
            )
            for r in raw.get("skip", [])
        ),
        arm_datasets={arm: tuple(names) for arm, names in raw.get("arm_datasets", {}).items()},
        model_arms=model_arms,
        shuffle_features=bool(raw.get("shuffle_features", True)),
    )
