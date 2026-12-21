from __future__ import annotations

import pandas as pd
import pytest

from beyondarena_studies.studies.time_ablation import tables as t

HASH = "-0123456789ab"


def results(arms_errors: dict, n_features: dict | None = None) -> pd.DataFrame:
    """A results table: ``arms_errors[(dataset, arm)]`` is the error of every model on every split."""
    rows = []
    for (dataset, arm), error in arms_errors.items():
        for model in t.MODELS:
            for split in t.SPLITS:
                single = model not in t.TREES
                rows.append(
                    {
                        "model": model,
                        "dataset": dataset + HASH,
                        "arm": arm,
                        "split": split,
                        "seed": 0,
                        "protocol": "single_fit" if single else "bagged",
                        "metric": "rmse",
                        "metric_error": error,
                        "n_features": (n_features or {}).get((dataset, arm)) if single else None,
                    }
                )
    return pd.DataFrame(rows)


def study() -> pd.DataFrame:
    errors, widths = {}, {}
    for dataset in t.LABELS:
        arms = ["base", "no_both"] + (["no_time"] if dataset in (t.HOTEL, t.SBERBANK, "kick") else [])
        for arm, error, width in zip(arms, (1.0, 0.9, 0.5), (40, 38, 20), strict=False):
            errors[(dataset, arm)] = error
            widths[(dataset, arm)] = width
    return results(errors, widths)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-34.2, "\\nkGainS{$-34\\%$}"),
        (-9.6, "\\nkGainS{$-10\\%$}"),
        (-3.0, "\\nkGainL{$-3\\%$}"),
        (-2.5, "\\nkNoise{$-2\\%$}"),
        (0.2, "\\nkNoise{$0\\%$}"),
        (4.0, "\\nkLoss{$+4\\%$}"),
        (61.0, "\\nkLossS{$+61\\%$}"),
        (None, "--"),
    ],
)
def test_shade(value, expected):
    assert t.shade(value) == expected


def test_change_is_relative_to_the_mean_base_and_needs_every_split():
    table = t.cells(results({("kick", "base"): 2.0, ("kick", "no_both"): 1.5}))
    assert t.change(table, "kick", "no_both", "Seldon") == pytest.approx(-25.0)
    assert t.change(table.iloc[1:], "kick", "no_both", "Seldon") is None
    assert t.change(table, "kick", "no_time", "Seldon") is None


def test_random_change_averages_draws_and_splits_against_its_own_base():
    arms = {("kick", "base"): 2.0} | {("kick", f"random_no_both_{d}"): 2.0 + d for d in range(3)}
    arms |= {("kick", f"random_nontime_no_both_{d}"): 1.0 for d in range(3)}
    table = t.cells(results(arms))
    assert t.random_change(table, "kick", "no_both", "XGBoost", non_time=False) == pytest.approx(50.0)
    assert t.random_change(table, "kick", "no_both", "XGBoost", non_time=True) == pytest.approx(-50.0)
    missing_draw = table[table.arm != "random_no_both_2"]
    assert t.random_change(missing_draw, "kick", "no_both", "XGBoost", non_time=False) is None


def test_cells_refuses_two_results_for_one_cell():
    table = results({("kick", "base"): 2.0})
    with pytest.raises(ValueError, match="more than one result"):
        t.cells(pd.concat([table, table]))


def test_columns_phrase():
    assert t.columns_phrase([(20, 45)] * 3) == "20 of 45 columns"
    assert t.columns_phrase([(8, 390), (8, 388), (8, 390)]) == "8 of 388--390 columns"
    assert t.columns_phrase([(103, 390), (103, 390), (101, 388)]) == "103 of 390 columns; 101 of 388 on one split"


def test_write_tables(tmp_path):
    base = results({(d, "base"): 1.0 for d in (t.HOTEL, t.SBERBANK, t.MERCEDES)})
    drawn = {(d, f"random_{a}_{k}"): 1.2 for d, a in t.RANDOM_ROWS for k in range(3)}
    random = pd.concat([base, results(drawn)])
    nontime_arms = {(t.SBERBANK, f"random_nontime_{a}_{k}"): 0.9 for a in ("no_both", "no_time") for k in range(3)}
    nontime = pd.concat([base, results(nontime_arms)])
    nontime = nontime[nontime.dataset.str.startswith(t.SBERBANK)]
    paths = t.write_tables(study(), random, nontime, tmp_path)
    assert [p.name for p in paths] == ["cells.csv", "tab_delta.tex", "tab_key.tex", "tab_random.tex", "tab_raw.tex"]

    delta = (tmp_path / "tab_delta.tex").read_text()
    assert "\\quad\\ds{hotel\\_booking} & " + " & ".join(["\\nkGainS{$-50\\%$}"] * 7) + " \\\\" in delta
    random_rows = (tmp_path / "tab_random.tex").read_text()
    assert "\\ds{hotel\\_booking}, \\arm{no\\_time} (20 of 40 columns)" in random_rows
    assert "\\quad random & " + " & ".join(["\\nkLossS{$+20\\%$}"] * 7) in random_rows
    assert random_rows.count("random, non-time") == 2
    key = (tmp_path / "tab_key.tex").read_text()
    assert "\\nkGap{$+0.0$}" in key and "\\textbf{1.000}" in key

    cells = pd.read_csv(tmp_path / "cells.csv")
    assert set(cells.source) == {"study", "random_control", "random_nontime_control"}
    assert t.compare_cells(cells, cells).empty
    changed = cells.assign(metric_error=cells.metric_error.where(cells.index != 0, 9.0))
    assert len(t.compare_cells(changed, cells)) == 1
