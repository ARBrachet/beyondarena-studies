# Time-feature ablation

In-context foundation models such as Seldon rank lower on BeyondArena's temporal splits than on its
IID splits. This study asks how much of that comes from the time columns: it reruns the benchmark's
own protocol on temporal datasets while removing or scrambling the columns that carry time, and
measures how each model's test error moves.

Code: `src/beyondarena_studies/studies/time_ablation/`. Configurations: `configs/time_ablation/`.

## What the study varies

BeyondArena encodes every datetime column with skrub's `DatetimeEncoder`. The columns that carry time
fall into three groups (`studies/time_ablation/arms.py`):

| Group | Columns |
|---|---|
| original | the time value as one number: `<date>_total_seconds`, or a numeric time index (mercedes_benz) |
| added | the calendar encodings BeyondArena adds: `<date>_year` and the circular month, day, hour, weekday |
| proxies | other columns that still give the date (hotel_booking's arrival date parts, kick's `VehYear`, sberbank's 95 macroeconomic indicators of the sale date) |

Each arm changes one thing, and every arm is compared with `base` on the same split:

| Arm | Change |
|---|---|
| `base` | none, the benchmark's own features |
| `no_orig` | original removed |
| `no_added` | added removed |
| `no_both` | original and added removed |
| `shuffle` | original and added permuted jointly across the training rows; test rows keep their values |
| `no_time` | original, added and proxies removed |

An arm runs where it changes something: mercedes_benz has a numeric time index and no datetime column
(so `no_orig` would equal `no_both` and `no_added` would equal `base`), and only sberbank,
hotel_booking and kick have proxy columns. `[arm_datasets]` in the configurations says so.

## Datasets and models

Datasets (BeyondArena temporal tasks, first three outer splits `r0f0`, `r1f0`, `r2f0`):

| Dataset | Task | Why it is here |
|---|---|---|
| mercedes_benz_greener_manufacturing | regression | Seldon ranks low on it |
| sberbank_housing_market_forecasting | regression | Seldon ranks low on it |
| hotel_booking_demand | binary | Seldon ranks low on it |
| coffee_rating_prediction | regression | control |
| kick | binary | control |
| garments_worker_productivity, california_house_prices_2020 | regression | other temporal dataset |
| anes_voting_2026 | binary | other temporal dataset |
| ghanas_indigenous_intel | multiclass | other temporal dataset |

The last four are the other temporal datasets with at least three splits and at most 50,000 training
rows; the comments of `study.toml` list the larger ones left out and why.

Models, each with its default config:

| Model | Protocol | Environment |
|---|---|---|
| XGBoost, LightGBM | bagged: the benchmark's exact run (8 inner folds, bag, refit) | main |
| Seldon, Seldon-Mini, TabICLv2 | single fit on the full training split | main |
| RealMLP (not in `study.toml`, can be added) | single fit on the full training split | main |
| Kumo-Tabular, Kumo-Tabular-Small | single fit on the full training split | kumo |

## Configurations

| Config | For |
|---|---|
| `smoke.toml` | a few minutes: one dataset, one split, three arms, Seldon-Mini and LightGBM |
| `study.toml` | the study: 9 datasets, arms `base`, `no_both`, `no_time`, 7 models, for a 24 GB GPU and 47 GB of RAM (settings for an 8 GB GPU in its comments) |
| `random_control.toml` | random-removal controls of `no_both` and `no_time` on the three datasets where Seldon ranks low |
| `random_nontime_control.toml` | the same on sberbank for Seldon and Seldon-Mini, drawn from the columns that are not time columns |

`beyondarena-studies diagnose --config ...` checks the raw splits with no model: where the test rows
fall in time relative to the training rows, which columns take one value per timestamp (how the
sberbank and hotel_booking proxies were found), and the positive rate per month for the binary tasks.

A proxy is a column fixed by the row's timestamp, not any column that correlates with time: a car's
price or a district's building age follow time but describe the row, and stay in `no_time`.
`scripts/verify_arms.py` checks, on a run's feature tables, that no column the timestamp fixes is left.
