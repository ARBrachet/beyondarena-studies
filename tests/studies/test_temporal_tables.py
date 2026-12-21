from __future__ import annotations

import numpy as np
import pandas as pd

from beyondarena_studies.studies.temporal_priors import tables as t

SPLITS = ("r0f0", "r1f0", "r2f0")


def experiment(designs: list[tuple[str, str]], error) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``results`` and ``datasets`` for two datasets per (prior, time axis); ``error(prior, model, arm)``."""
    results, datasets = [], []
    for prior, axis in designs:
        for k in range(2):
            name = f"tp_{prior}_tiny_r{k}_{axis}"
            row = {"dataset": name, "prior": prior, "time_axis": axis, "size": "tiny"}
            for split in SPLITS:
                row[f"{split}_oracle_rmse"] = 1.0
                # The shift of shift_test falls in r2f0's test rows: the newer splits train on it.
                seen = 0 if split == "r2f0" else 10
                row[f"{split}_post_shift_train_rows"] = seen if prior == "shift_test" else np.nan
                for model in t.ERROR_MODELS:
                    for arm in ("base", "no_both"):
                        results.append(
                            {"model": model, "dataset": name, "arm": arm, "split": split, "seed": 0,
                             "metric_error": error(prior, model, arm)}
                        )  # fmt: skip
            datasets.append(row)
    return pd.DataFrame(results), pd.DataFrame(datasets)


def pattern_study():
    def error(prior, model, arm):
        base = 1.5 if (prior == "trend" and model == "Seldon") else 1.0
        return base * (1.2 if prior == "trend" and arm == "no_both" else 1.0)

    priors = ["const", "trend", "season", "ar", "gp", "shift_train", "shift_test"]
    return experiment([(p, "hour") for p in priors], error)


def time_column_study():
    axes = ["hour", "day", "minute", "index", "unix"]
    designs = [("trend", a) for a in axes] + [("season", a) for a in [*axes, "aligned"]]
    return experiment(designs, lambda prior, model, arm: 0.9 if arm == "no_both" and prior == "season" else 1.0)


def test_error_table_bolds_the_best_unless_every_model_ties():
    rows = t.error_table(*pattern_study()).splitlines()
    assert rows[0] == "Constant & " + " & ".join(["1.00"] * len(t.ERROR_MODELS)) + " \\\\"
    assert rows[1].startswith("Linear trend & 1.50 & \\textbf{1.00} & ")
    assert rows[6].startswith("Shift, end of training & ") and rows[7].startswith("Shift, test rows only & ")


def test_time_table_bolds_ratios_whose_interval_excludes_one():
    rows = t.time_table(*pattern_study()).splitlines()
    assert rows[1] == "Linear trend & " + " & ".join(["\\textbf{1.20}"] * len(t.MODELS)) + " \\\\"
    assert rows[0] == "Constant & " + " & ".join(["1.00"] * len(t.MODELS)) + " \\\\"


def test_write_tables(tmp_path):
    for name, (results, datasets) in (("patterns", pattern_study()), ("time_columns", time_column_study())):
        (tmp_path / name).mkdir()
        results.to_csv(tmp_path / name / "results.csv", index=False)
        datasets.to_csv(tmp_path / name / "datasets.csv", index=False)
    paths = t.write_tables(tmp_path / "patterns", tmp_path / "time_columns", tmp_path / "out")
    assert [p.name for p in paths] == ["tab_error.tex", "tab_time.tex", "tab_representation.tex"]
    representation = (tmp_path / "out" / "tab_representation.tex").read_text().splitlines()
    assert representation[0] == "\\multicolumn{9}{l}{\\emph{Seasonality, cycle of arbitrary length}} \\\\"
    assert representation[1] == "\\quad hourly dates & " + " & ".join(["\\textbf{0.90}"] * len(t.MODELS)) + " \\\\"
    assert len(representation) == 14


def test_compare_results():
    results, _ = pattern_study()
    assert t.compare_results(results, results).empty
    changed = results.assign(metric_error=results.metric_error.where(results.index != 0, 9.0))
    assert len(t.compare_results(changed, results)) == 1
    assert t.compare_results(results.iloc[1:], results).shape[0] == 1
