"""Check, on the exported feature tables of a run, that each time arm changes only the time columns.

Reads the parquet tables, the single-fit result records and, for synthetic runs, the truth records.
Fits nothing. Prints Markdown tables.

Usage, from the repository root::

    python -P scripts/verify_arms.py outputs/time_ablation/laptop_8gb
    python -P scripts/verify_arms.py outputs/temporal_priors/smoke
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from beyondarena_studies.studies.time_ablation.arms import NUMERIC_TIME_COLUMNS
from beyondarena_studies.studies.time_ablation.diagnostics import date_determined_columns


def time_values(columns: list[str]) -> list[str]:
    """The columns of ``base`` that hold a time value itself, one per raw date (the split's first)."""
    return [c for c in columns if c.endswith("_total_seconds") or c in NUMERIC_TIME_COLUMNS]


def timestamp_columns_left(X: pd.DataFrame, X_base: pd.DataFrame, times: list[str]) -> list[str]:
    """Columns of an arm's training rows that take one value per timestamp of any of ``base``'s dates."""
    found: list[str] = []
    for t in times:
        frame = X.assign(**{f"__{t}": X_base[t].to_numpy()})
        found += [c for c in date_determined_columns(frame, f"__{t}") if c not in found]
    return found


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and a.reset_index(drop=True).equals(b.reset_index(drop=True))


def load(split_dir: Path) -> dict[str, pd.DataFrame]:
    return {f: pd.read_parquet(split_dir / f"{f}.parquet") for f in ("X_train", "X_test", "y_train", "y_test")}


def check_tables(run_dir: Path) -> list[dict]:
    rows = []
    features = run_dir / "features"
    for ds_dir in sorted(p for p in features.iterdir() if p.is_dir()):
        if not (ds_dir / "base").is_dir():
            continue
        for split_dir in sorted((ds_dir / "base").iterdir()):
            split = split_dir.name
            b = load(split_dir)
            times = time_values(list(b["X_train"].columns))
            tref = times[0] if times else None
            t_train = b["X_train"][tref] if tref else None
            t_test = b["X_test"][tref] if tref else None
            base_row = {
                "dataset": ds_dir.name, "split": split, "arm": "base",
                "n_train": len(b["X_train"]), "n_test": len(b["X_test"]), "n_cols": b["X_train"].shape[1],
                "time_ref": tref,
                "train_sorted": bool(t_train.is_monotonic_increasing) if tref else None,
                "train_before_test": bool(t_train.max() <= t_test.min()) if tref else None,
                "test_rows_in_train_range": float((t_test <= t_train.max()).mean()) if tref else None,
                # Below 2, timestamps barely repeat and the timestamp-column test has no evidence to use.
                "rows_per_timestamp": len(t_train) / t_train.nunique() if tref else None,
            }  # fmt: skip
            rows.append(base_row)
            for arm_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir() and p.name != "base"):
                if not (arm_dir / split).is_dir():
                    continue
                a = load(arm_dir / split)
                row = {"dataset": ds_dir.name, "split": split, "arm": arm_dir.name}
                row["labels_identical"] = same(a["y_train"], b["y_train"]) and same(a["y_test"], b["y_test"])
                if arm_dir.name == "shuffle":
                    changed = [c for c in b["X_train"].columns if not b["X_train"][c].equals(a["X_train"][c])]
                    rest = [c for c in b["X_train"].columns if c not in changed]
                    row["columns_identical"] = list(a["X_train"].columns) == list(b["X_train"].columns)
                    row["changed"] = changed
                    row["permutation_of_own_values"] = all(
                        np.array_equal(np.sort(b["X_train"][c].to_numpy()), np.sort(a["X_train"][c].to_numpy()))
                        for c in changed
                    )
                    row["other_train_columns_identical"] = same(a["X_train"][rest], b["X_train"][rest])
                    row["test_identical"] = same(a["X_test"], b["X_test"])
                else:
                    kept = list(a["X_train"].columns)
                    row["added"] = [c for c in kept if c not in b["X_train"].columns]
                    row["dropped"] = [c for c in b["X_train"].columns if c not in kept]
                    row["kept_identical"] = (
                        not row["added"]
                        and same(a["X_train"], b["X_train"][kept])
                        and same(a["X_test"], b["X_test"][kept])
                    )
                    if times:
                        row["timestamp_columns_left"] = timestamp_columns_left(a["X_train"], b["X_train"], times)
                rows.append(row)
    return rows


def check_single_fits(run_dir: Path) -> list[dict]:
    """Across arms, for each (model, dataset, split, seed): the same rows and the same hyperparameters."""
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for path in sorted((run_dir / "single_fit").glob("*/*/*/*.json")):
        r = json.loads(path.read_text())
        groups[(r["model"], r["dataset"], r["split"], r["seed"])][r["arm"]] = r
    out = []
    for (model, dataset, split, _seed), by_arm in sorted(groups.items()):
        if "base" not in by_arm or len(by_arm) < 2:
            continue
        b = by_arm["base"]
        for arm, r in by_arm.items():
            if arm == "base":
                continue
            out.append({
                "model": model, "dataset": dataset, "split": split, "arm": arm,
                "same_rows": (r["n_train"], r["n_test"]) == (b["n_train"], b["n_test"]),
                # None when a record predates the field (results copied from an older run, see `provenance`).
                "same_hyperparameters": (
                    r["hyperparameters"] == b["hyperparameters"]
                    if "hyperparameters" in r and "hyperparameters" in b
                    else None
                ),
                "same_device": r.get("device") == b.get("device"),
                "feature_difference": b["n_features"] - r["n_features"],
            })  # fmt: skip
    return out


def check_synthetic_truth(run_dir: Path) -> list[dict]:
    """Each split's training rows come before its test rows on the generation grid, and the exported
    labels are the generated target values."""
    out = []
    for truth_json in sorted((run_dir / "tasks" / "truth").glob("*.json")):
        t = json.loads(truth_json.read_text())
        grid = pd.read_parquet(truth_json.with_suffix(".parquet"))
        y_col = "y"
        for s in t["splits"]:
            table = run_dir / "features" / t["name"] / "base" / s["split"]
            row = {
                "dataset": t["name"], "split": s["split"],
                "last_train_index": s["last_train_index"], "cutoff_index": s["cutoff_index"],
                "train_before_cutoff": s["last_train_index"] < s["cutoff_index"],
            }  # fmt: skip
            if table.is_dir() and y_col in grid.columns:
                y_train = pd.read_parquet(table / "y_train.parquet")["y"].to_numpy()
                y_test = pd.read_parquet(table / "y_test.parquet")["y"].to_numpy()
                g_train = grid.iloc[: s["train_stop"]]
                g_test = grid.iloc[s["test_start"] : s["test_stop"]]
                row["labels_are_generated_y"] = np.allclose(y_train, g_train[y_col]) and np.allclose(
                    y_test, g_test[y_col]
                )
                row["test_grid_starts_at_cutoff"] = int(g_test["grid_index"].min()) >= s["cutoff_index"]
            out.append(row)
    return out


def markdown(rows: list[dict], columns: list[str]) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.2f}"
        if isinstance(v, list):
            return ", ".join(map(str, v)) if len(v) <= 6 else ", ".join(map(str, v[:6])) + f", ... ({len(v)})"
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def main(run_dir: Path) -> None:
    tables = check_tables(run_dir)
    print(f"## {run_dir}\n\n### Base tables\n")
    print(markdown([r for r in tables if r["arm"] == "base"],
                   ["dataset", "split", "n_train", "n_test", "n_cols", "time_ref", "train_sorted",
                    "train_before_test", "test_rows_in_train_range", "rows_per_timestamp"]))  # fmt: skip
    print("\n### Drop arms against base\n")
    print(markdown([r for r in tables if r["arm"] not in ("base", "shuffle")],
                   ["dataset", "split", "arm", "labels_identical", "kept_identical", "added", "dropped",
                    "timestamp_columns_left"]))  # fmt: skip
    shuffles = [r for r in tables if r["arm"] == "shuffle"]
    if shuffles:
        print("\n### Shuffle arm against base\n")
        shuffle_columns = ["dataset", "split", "labels_identical", "columns_identical", "changed",
                           "permutation_of_own_values", "other_train_columns_identical", "test_identical"]  # fmt: skip
        print(markdown(shuffles, shuffle_columns))
    fits = check_single_fits(run_dir)
    if fits:
        bad = [f for f in fits if not (f["same_rows"] and f["same_device"]) or f["same_hyperparameters"] is False]
        compared = sum(f["same_hyperparameters"] is not None for f in fits)
        print(f"\n### Single-fit records\n\n{len(fits)} (model, dataset, split, arm) records compared with base: "
              f"rows and device for all, hyperparameters for the {compared} pairs where both records hold them. "
              f"{len(bad)} differ.")  # fmt: skip
        if bad:
            print(markdown(bad, list(bad[0])))
    if (run_dir / "tasks" / "truth").is_dir():
        print("\n### Synthetic truth records\n")
        truth = check_synthetic_truth(run_dir)
        print(markdown(truth, list(truth[0])))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
        print()
