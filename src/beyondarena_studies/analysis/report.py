"""A markdown report of one study: coverage, arm effects, gap to XGBoost, and the hosted check."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from beyondarena_studies.analysis import effects as analysis
from beyondarena_studies.config import ExperimentConfig
from beyondarena_studies.pipeline.models import ALL_MODELS
from beyondarena_studies.pipeline.single_fit import failures_path, model_cells
from beyondarena_studies.util import read_jsonl, short_name


def _markdown(df: pd.DataFrame, floatfmt: str = ".1f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_(no results yet)_"


def coverage(config: ExperimentConfig, results: pd.DataFrame) -> pd.DataFrame:
    """Per model: cells planned, done, skipped by a rule, and failed (single fits, without a result since)."""
    key = ["model", "dataset", "arm", "split", "seed"]
    done = set(results[key].astype(str).itertuples(index=False, name=None)) if len(results) else set()
    failed = {
        tuple(str(r[k]) for k in key) for r in read_jsonl(failures_path(config.single_fit_dir))
    } - done  # fmt: skip
    rows = []
    for model in [*config.single_fit_models, *config.bagged_models]:
        cells = model_cells(config, model)
        rows.append(
            {
                "model": model,
                "planned": len(cells),
                "done": sum(c[0] == model for c in done),
                "skipped": sum(bool(config.skip_reason(c.model, c.dataset, c.arm, c.split)) for c in cells),
                "failed": sum(c[0] == model for c in failed),
            }
        )
    return pd.DataFrame(rows)


def build_report(config: ExperimentConfig, results: pd.DataFrame, hosted: pd.DataFrame | None = None) -> str:
    """The report as markdown. ``hosted`` (BeyondArena's results) adds the reproduction check."""
    shown = results.assign(dataset=results.dataset.map(short_name)) if len(results) else results
    effects = analysis.arm_effects(shown) if len(shown) else pd.DataFrame()
    parts = [
        f"# {config.name}",
        "",
        f"Datasets: {', '.join(map(short_name, config.datasets))}. Splits: {', '.join(map(str, config.splits))}. "
        f"Seeds: {', '.join(map(str, config.seeds))}.",
        "",
        "Test error is RMSE for regression, 1 - ROC AUC for binary classification and log loss for multiclass; "
        "lower is better.",
        "",
        "## Coverage",
        "",
        _markdown(coverage(config, results)),
        "",
        "## Change in test error vs the base arm",
        "",
        "Mean over splits (and seeds) of the paired change, in percent; in brackets, the pairs where the "
        "arm lowered the error over the pairs compared.",
        "",
    ]
    if len(effects):
        parts.append(analysis.arm_effect_table(effects).reset_index().to_markdown(index=False))
    else:
        parts.append("_(no paired results yet)_")

    if len(shown) and "XGBoost" in set(shown.model):
        gap = analysis.gap_to_reference(shown)
        gap_table = gap.pivot_table(index=["dataset", "model"], columns="arm", values="mean_gap_pct").round(1)
        gap_table = gap_table.astype(object).where(gap_table.notna(), "").reset_index()
        parts += [
            "",
            "## Gap to XGBoost on its own features",
            "",
            "Mean of error / XGBoost base error - 1, in percent. An arm that shrinks a model's gap explains "
            "that part of it.",
            "",
            _markdown(gap_table),
        ]

    if hosted is not None and len(results):
        comparison = analysis.compare_with_hosted(
            results, hosted, {name: spec.hosted_method for name, spec in ALL_MODELS.items()}
        )
        parts += [
            "",
            "## Base arm vs the hosted BeyondArena results",
            "",
            "Ratio of this run's test error to the benchmark's, per split. RealMLP runs a single fit here "
            "where the benchmark bags eight models, so its ratio sits above 1.",
            "",
            _markdown(analysis.hosted_ratio_summary(comparison), floatfmt=".3f"),
        ]
    return "\n".join(parts) + "\n"


def write_report(config: ExperimentConfig, results: pd.DataFrame, hosted: pd.DataFrame | None = None) -> Path:
    """Write ``<output_dir>/report.md`` and return its path."""
    path = config.output_dir / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(config, results, hosted), encoding="utf-8")
    return path
