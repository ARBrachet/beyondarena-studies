from __future__ import annotations

import pandas as pd
import pytest

from beyondarena_studies.analysis import effects as analysis


def make_results(rows):
    return pd.DataFrame(rows, columns=["model", "dataset", "arm", "split", "seed", "protocol", "metric_error"])


@pytest.fixture
def results():
    rows = []
    for split, base_error in [("r0f0", 0.20), ("r1f0", 0.10), ("r2f0", 0.40)]:
        rows += [
            ("Seldon", "hotel", "base", split, 0, "single_fit", base_error),
            ("Seldon", "hotel", "no_orig", split, 0, "single_fit", base_error * 0.8),  # -20% on every split
            ("XGBoost", "hotel", "base", split, 0, "bagged", base_error / 2),
            ("XGBoost", "hotel", "no_orig", split, 0, "bagged", base_error / 2 * 1.1),  # +10%
        ]
    rows.append(("Seldon", "hotel", "shuffle", "r0f0", 0, "single_fit", 0.22))  # one split only: +10%
    return make_results(rows)


def test_arm_effects_are_paired_by_split(results):
    effects = analysis.arm_effects(results).set_index(["model", "arm"])
    seldon = effects.loc[("Seldon", "no_orig")]
    assert seldon.mean_change_pct == pytest.approx(-20)
    assert (seldon.n, seldon.n_improved) == (3, 3)
    assert effects.loc[("XGBoost", "no_orig")].mean_change_pct == pytest.approx(10)
    assert effects.loc[("Seldon", "shuffle")].n == 1


def test_arm_without_base_is_not_compared():
    results = make_results([("Seldon", "hotel", "no_orig", "r0f0", 0, "single_fit", 0.1)])
    assert analysis.paired_changes(results).empty


def test_gap_to_reference(results):
    gap = analysis.gap_to_reference(results).set_index(["model", "arm"])
    assert gap.loc[("Seldon", "base")].mean_gap_pct == pytest.approx(100)  # twice XGBoost's error
    assert gap.loc[("Seldon", "no_orig")].mean_gap_pct == pytest.approx(60)
    assert gap.loc[("XGBoost", "base")].mean_gap_pct == pytest.approx(0)


def test_gap_uses_only_splits_where_the_model_has_a_base(results):
    # Seldon loses its base on r1f0 (say, out of memory): its no_orig gap must leave r1f0 out too.
    results = results[~((results.model == "Seldon") & (results.arm == "base") & (results.split == "r1f0"))]
    gap = analysis.gap_to_reference(results).set_index(["model", "arm"])
    assert gap.loc[("Seldon", "no_orig")].n == 2


def test_compare_with_hosted_matches_split_on_repeat(results):
    hosted = pd.DataFrame(
        {
            "method": ["XGB (default)", "XGB (default)", "TA-SELDON (default)"],
            "dataset": ["hotel"] * 3,
            "fold": [0, 2, 0],
            "metric_error": [0.10, 0.40, 0.25],
        }
    )
    comparison = analysis.compare_with_hosted(
        results, hosted, {"XGBoost": "XGB (default)", "Seldon": "TA-SELDON (default)"}
    ).set_index(["model", "split"])
    assert comparison.loc[("XGBoost", "r0f0")].ratio == pytest.approx(1.0)
    assert comparison.loc[("XGBoost", "r2f0")].ratio == pytest.approx(0.5)
    assert comparison.loc[("Seldon", "r0f0")].ratio == pytest.approx(0.8)
    assert len(comparison) == 3
