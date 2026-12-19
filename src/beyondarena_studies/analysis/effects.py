"""The study's summaries, computed from the tidy results table (``analysis/results.py``).

Every comparison is paired: an arm is compared with the base arm of the same model, dataset, split
and seed, so the split-to-split differences in difficulty cancel out. Changes are in percent of the
base error; negative means the arm lowered the error (helped the model).
"""

from __future__ import annotations

import pandas as pd

from beyondarena_studies.config import BENCHMARK_SEED, Split

PAIR_KEY = ["model", "dataset", "split", "seed"]


def paired_changes(results: pd.DataFrame, base_arm: str = "base") -> pd.DataFrame:
    """Per (model, dataset, split, seed) and arm, the change in test error vs ``base_arm``, in percent.

    Returns columns ``model, dataset, split, seed, arm, metric_error, base_error, change_pct``. A cell
    whose base result is missing has no change.
    """
    base = results[results.arm == base_arm].set_index(PAIR_KEY).metric_error.rename("base_error")
    other = results[results.arm != base_arm].join(base, on=PAIR_KEY, how="inner")
    other = other.assign(change_pct=(other.metric_error / other.base_error - 1) * 100)
    return other[[*PAIR_KEY, "arm", "metric_error", "base_error", "change_pct"]].reset_index(drop=True)


def arm_effects(results: pd.DataFrame, base_arm: str = "base") -> pd.DataFrame:
    """Per model, dataset and arm: mean change vs base (percent), number of pairs, number improved.

    ``n_improved`` counts the paired cells where the arm lowered the error. With three splits, an
    effect that has the same sign on 3 of 3 splits and is larger than the split-to-split spread is
    worth reading; one of about 1% or that flips sign is not.
    """
    changes = paired_changes(results, base_arm)
    grouped = changes.groupby(["model", "dataset", "arm"])
    return pd.DataFrame(
        {
            "mean_change_pct": grouped.change_pct.mean(),
            "min_change_pct": grouped.change_pct.min(),
            "max_change_pct": grouped.change_pct.max(),
            "n": grouped.change_pct.size(),
            "n_improved": grouped.change_pct.apply(lambda s: int((s < 0).sum())),
        }
    ).reset_index()


def arm_effect_table(effects: pd.DataFrame) -> pd.DataFrame:
    """``arm_effects`` as a model x dataset grid per arm, each cell ``mean (n_improved/n)``."""
    cell = effects.apply(
        lambda r: f"{r.mean_change_pct:+.1f}% ({r.n_improved}/{r.n})", axis=1
    ) if len(effects) else pd.Series(dtype=str)  # fmt: skip
    table = effects.assign(cell=cell).pivot_table(
        index=["dataset", "model"], columns="arm", values="cell", aggfunc="first"
    )
    return table.fillna("")


def gap_to_reference(
    results: pd.DataFrame, reference_model: str = "XGBoost", reference_arm: str = "base"
) -> pd.DataFrame:
    """Per model, dataset and arm: the mean gap in test error to ``reference_model`` under ``reference_arm``.

    The reference is matched per split (the bagged reference has the benchmark seed only, so it is
    matched on split for every seed). Only the splits where the model also has a base result count, so
    every arm of a model is averaged over the same splits as its base. A gap of +20% means 20% more
    error than XGBoost on its own features; an arm that shrinks a model's gap explains that much of it.
    """
    reference = results[(results.model == reference_model) & (results.arm == reference_arm)]
    reference = reference.groupby(["dataset", "split"]).metric_error.mean().rename("reference_error")
    with_base = results[results.arm == "base"].set_index(PAIR_KEY).index
    paired = results[results.set_index(PAIR_KEY).index.isin(with_base)]
    joined = paired.join(reference, on=["dataset", "split"], how="inner")
    joined = joined.assign(gap_pct=(joined.metric_error / joined.reference_error - 1) * 100)
    grouped = joined.groupby(["model", "dataset", "arm"])
    return pd.DataFrame({"mean_gap_pct": grouped.gap_pct.mean(), "n": grouped.gap_pct.size()}).reset_index()


def compare_with_hosted(results: pd.DataFrame, hosted: pd.DataFrame, hosted_methods: dict[str, str]) -> pd.DataFrame:
    """The base arm of this run against the hosted BeyondArena results of the same default configs.

    ``hosted`` is ``BeyondArenaContext().load_results()``; ``hosted_methods`` maps a model name to its
    hosted method (``models.ALL_MODELS[name].hosted_method``). Temporal tasks have one fold per repeat,
    so the hosted ``fold`` column (the split index) equals the repeat. Returns one row per matched
    split with ``ratio = metric_error / hosted_error``; a ratio near 1 means the rerun reproduces the
    benchmark.
    """
    base = results[(results.arm == "base") & (results.seed == BENCHMARK_SEED)].copy()
    base["hosted_method"] = base.model.map(hosted_methods)
    parsed = base.split.map(Split.parse)
    base = base[parsed.map(lambda s: s.fold == 0)].assign(split_index=parsed.map(lambda s: s.repeat))
    ref = hosted[["method", "dataset", "fold", "metric_error"]].rename(
        columns={"method": "hosted_method", "fold": "split_index", "metric_error": "hosted_error"}
    )
    merged = base.merge(ref, on=["hosted_method", "dataset", "split_index"], how="inner")
    merged["ratio"] = merged.metric_error / merged.hosted_error
    return merged[["model", "protocol", "dataset", "split", "metric_error", "hosted_error", "ratio"]]


def hosted_ratio_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Per model: number of matched splits and the mean, median, min and max of the error ratio."""
    grouped = comparison.groupby(["model", "protocol"]).ratio
    return grouped.agg(["count", "mean", "median", "min", "max"]).reset_index()
