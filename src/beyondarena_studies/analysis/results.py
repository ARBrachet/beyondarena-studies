"""Gather the results of both protocols into one tidy table.

One row per (model, dataset, arm, split, seed) with the test error (``metric_error``: RMSE for
regression, 1 - ROC AUC for binary classification, log loss for multiclass; lower is better) and the
protocol that produced it.

``provenance`` is empty for a result this code produced. A result copied in from another run says
where it comes from: a ``"provenance"`` field in a single-fit JSON, a ``PROVENANCE.txt`` next to a
bagged ``results.pkl``.
"""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import pandas as pd

from beyondarena_studies.config import BENCHMARK_SEED, ExperimentConfig, Split

COLUMNS = ["model", "dataset", "arm", "split", "seed", "protocol", "metric", "metric_error", "fit_s", "n_features"]


def collect_single_fits(single_fit_dir: Path) -> pd.DataFrame:
    """Read every ``<model>/<dataset>/<arm>/<split>_seed<k>.json`` under ``single_fit_dir``."""
    rows = [json.loads(path.read_text()) for path in sorted(single_fit_dir.glob("*/*/*/*_seed*.json"))]
    return pd.DataFrame(rows, columns=None if rows else COLUMNS)


#: Modules whose classes a TabArena ``results.pkl`` may hold: arrays, frames, and the fitted
#: preprocessing objects AutoGluon and TabArena record next to the scores.
_ALLOWED_MODULES = ("numpy", "pandas", "autogluon", "tabarena", "collections", "datetime")
#: Harmless builtins and the helpers the pickle protocol itself calls.
_ALLOWED_GLOBALS = {
    ("builtins", name) for name in ("set", "frozenset", "slice", "range", "complex", "bytearray", "object")
} | {("copyreg", "_reconstructor"), ("_codecs", "encode")}


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickle only the classes a TabArena result needs.

    A pickle can name any importable callable (``os.system``, ``builtins.eval``) and have it called while
    loading. This unpickler refuses every global outside numpy, pandas, AutoGluon, TabArena and a few
    standard containers, so reading a results folder someone else shared cannot run code.
    """

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED_GLOBALS or module.split(".")[0] in _ALLOWED_MODULES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a results file")


def load_result(path: Path) -> dict:
    """Read one gzip-pickled TabArena ``results.pkl`` with ``RestrictedUnpickler``."""
    with gzip.open(path, "rb") as f:
        return RestrictedUnpickler(f).load()


def _model_name(framework: str) -> str:
    """The study's name of a bagged TabArena model.

    ``XGBoost_c1_BAG_L1`` (TabArena's name for the default config, bagged) becomes ``XGBoost``, and
    ``TA-Seldon_c1_BAG_L1`` becomes ``Seldon``: TabArena prefixes the models it wraps with ``TA-``.
    """
    return framework.split("_c1_")[0].removeprefix("TA-")


def _provenance(result_dir: Path) -> str | None:
    marker = result_dir / "PROVENANCE.txt"
    return marker.read_text(encoding="utf-8").strip() if marker.exists() else None


def collect_bagged(bagged_dir: Path) -> pd.DataFrame:
    """Read the ``results.pkl`` files of every arm's TabArena experiment folder under ``bagged_dir``.

    They are gzip pickles written by TabArena, read with ``RestrictedUnpickler``.
    """
    rows = []
    for path in sorted(bagged_dir.glob("*/data/*/*/*/results.pkl")):
        arm = path.relative_to(bagged_dir).parts[0]
        result = load_result(path)
        task = result["task_metadata"]
        rows.append(
            {
                "model": _model_name(result["framework"]),
                "dataset": task["name"],
                "arm": arm,
                "split": str(Split(task["repeat"], task["fold"])),
                "seed": BENCHMARK_SEED,
                "protocol": "bagged",
                "metric": result["metric"],
                "metric_error": result["metric_error"],
                "metric_error_val": result.get("metric_error_val"),
                "fit_s": result.get("time_train_s"),
                "provenance": _provenance(path.parent),
            }
        )
    return pd.DataFrame(rows, columns=None if rows else COLUMNS)


def dataset_names(names: pd.Series, datasets: tuple[str, ...]) -> pd.Series:
    """The study's name for each result's dataset.

    TabArena names a bagged result after its task, ``<task name>-<task id>``. A BeyondArena dataset is
    configured under that name; a synthetic dataset is configured under the task name alone, which is what a
    single fit records, so the id is dropped when the name without it is one of ``datasets``.
    """
    known = set(datasets)
    stripped = names.str.rsplit("-", n=1).str[0]
    return names.where(names.isin(known) | ~stripped.isin(known), stripped)


def collect(config: ExperimentConfig) -> pd.DataFrame:
    """All results of the study, restricted to its datasets, arms and splits."""
    frames = [f for f in (collect_single_fits(config.single_fit_dir), collect_bagged(config.bagged_dir)) if len(f)]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = dataset_names(df.dataset, config.datasets)
    keep = df.dataset.isin(config.datasets) & df.arm.isin(config.arms) & df.split.isin([str(s) for s in config.splits])
    return df[keep].sort_values(["model", "dataset", "arm", "split", "seed"]).reset_index(drop=True)


def write_results(config: ExperimentConfig, df: pd.DataFrame | None = None) -> Path:
    """Write ``<output_dir>/results.csv`` (and ``datasets.csv`` for a synthetic source) and return its path.

    ``df`` is the table ``collect`` returns; it is collected here when not given.
    """
    df = collect(config) if df is None else df
    path = config.output_dir / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    write_dataset_table(config)
    return path


def write_dataset_table(config: ExperimentConfig) -> Path | None:
    """Write ``<output_dir>/datasets.csv``: what each synthetic dataset's generator drew (its record's
    ``summary``: the design, the drawn parameters, the oracle error per split). None for a BeyondArena source
    or when no built dataset recorded its generation."""
    if config.source != "synthetic":
        return None
    table = config.task_source().dataset_table(list(config.datasets))
    if table.empty:
        return None
    path = config.output_dir / "datasets.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path
