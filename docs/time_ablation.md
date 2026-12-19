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
| garments_worker_productivity, california_house_prices_2020 | regression | `l4_24gb.toml` only |
| anes_voting_2026 | binary | `l4_24gb.toml` only |
| ghanas_indigenous_intel | multiclass | `l4_24gb.toml` only |

The last four are the other temporal datasets with at least three splits and at most 50,000 training
rows; the comments of `l4_24gb.toml` list the larger ones left out and why.

Models, each with its default config:

| Model | Protocol | Environment |
|---|---|---|
| XGBoost, LightGBM | bagged: the benchmark's exact run (8 inner folds, bag, refit) | main |
| Seldon, Seldon-Mini, TabICLv2 | single fit on the full training split | main |
| RealMLP | single fit on the full training split | main |
| Kumo-Tabular, Kumo-Tabular-Small | single fit on the full training split | kumo |

## Configurations

| Config | For |
|---|---|
| `smoke.toml` | a few minutes: one dataset, one split, three arms, Seldon-Mini and LightGBM |
| `default.toml` | the full study on a machine with a 24 GB GPU or more and 64 GB of RAM |
| `laptop_8gb.toml` | the first reference run: 8 GB GPU, 32 GB RAM, memory limits and the cells that did not fit |
| `l4_24gb.toml` | the 9 datasets on one NVIDIA L4 (24 GB GPU, 47 GB RAM), arms `base`, `no_both`, `no_time` |
| `l4_24gb_sberbank95.toml` | sberbank's `no_time` arm again, with the 95-indicator proxy list (see below) |

`beyondarena-studies diagnose --config ...` checks the raw splits with no model: where the test rows
fall in time relative to the training rows, which columns take one value per timestamp (how the
sberbank and hotel_booking proxies were found), and the positive rate per month for the binary tasks.

A proxy is a column fixed by the row's timestamp, not any column that correlates with time: a car's
price or a district's building age follow time but describe the row, and stay in `no_time`. Until
2026-12-19 the sberbank list held 81 indicators, found by grouping rows by month; 14 more were added then
(7 daily exchange rates and stock indices, 2 deposit series, 5 two-valued yearly indicators left out of
the old list), so `no_time` results on sberbank from before that date kept them. `scripts/verify_arms.py` checks, on a run's feature tables, that no column the timestamp fixes is left.

## Notes on the L4 run

These say which settings each cell of `l4_24gb.toml` was fitted with, where the configuration changed
during the run. None of the changes affects the predictions beyond rounding (README, "Reproducibility").

- `seldon_low_memory`: only Seldon's six california_house_prices cells used it, after the default path
  ran out of the card's memory; Seldon's other 57 cells and all of Seldon-Mini's came before.
- `tabicl_cpu_offload_fraction = 0.4`: set after a california_house_prices fit of TabICLv2 spent five
  hours rereading offloaded files; 52 of TabICLv2's 63 cells came before.
- RealMLP was dropped for time after 33 of its 63 cells (mercedes_benz, sberbank, hotel_booking,
  coffee_rating, and kick's `base` arm).
- sberbank's `no_time` cells used the 81-indicator list. `l4_24gb_sberbank95.toml` refits them with
  the 95 indicators, in its own output folder; its `base` results are copied from the L4 run and
  marked as such in their `provenance` field.
