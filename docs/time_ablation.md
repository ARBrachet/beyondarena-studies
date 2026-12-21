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
| `cycles_only` | original and `<date>_year` removed: only the circular calendar of the time columns stays |
| `seconds_only_no_proxy` | added and proxies removed: only the time value stays |
| `cycles_only_no_proxy` | original, `<date>_year` and proxies removed: only the circular calendar stays |

An arm runs where it changes something: mercedes_benz has a numeric time index and no datetime column
(so `no_orig` would equal `no_both` and `no_added` would equal `base`), and only sberbank,
hotel_booking and kick have proxy columns. `[arm_datasets]` in the configurations says so.

A datetime column counts as time only when it says when the row was recorded. california_house_prices_2020
has three dates that describe the house (`Listed On`, `Last Sold On`, `Year built`), while its temporal
split runs on `time_index`; the arms keep the three dates as ordinary features
(`arms.DATE_ATTRIBUTE_COLUMNS`), so `no_both` removes `time_index` alone there.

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
| `time_parts.toml` | sberbank and hotel_booking: is a model misled by the time value (past the training range on a temporal split) or by the calendar cycles? The time value alone (`no_added`, `seconds_only_no_proxy`) against the cycles alone (`cycles_only`, `cycles_only_no_proxy`) |

`beyondarena-studies diagnose --config ...` checks the raw splits with no model: where the test rows
fall in time relative to the training rows, which columns take one value per timestamp (how the
sberbank and hotel_booking proxies were found), and the positive rate per month for the binary tasks.

A proxy is a column fixed by the row's timestamp, not any column that correlates with time: a car's
price or a district's building age follow time but describe the row, and stay in `no_time`.
`scripts/verify_arms.py` checks, on a run's feature tables, that no column the timestamp fixes is left.

## Reproducing the report

The report's tables come from `study.toml`, `random_control.toml` and `random_nontime_control.toml`,
run on one NVIDIA L4 (24 GB), 8 CPUs and 47 GB of RAM with the environments of `envs/*.lock.txt` (see the
README). Each dataset is evaluated on its first three outer splits; the benchmark has 3 to 30 on these
datasets, so the errors and ranks here are not those of the leaderboard, which averages every split.

```bash
MAIN=.venv-main/bin/beyondarena-studies
KUMO=.venv-kumo/bin/beyondarena-studies
for c in study random_control random_nontime_control; do
  $MAIN run --config configs/time_ablation/$c.toml
done
$KUMO fit-single --config configs/time_ablation/study.toml
$KUMO fit-single --config configs/time_ablation/random_control.toml
$MAIN report --config configs/time_ablation/study.toml --hosted
$MAIN report --config configs/time_ablation/random_control.toml
$MAIN report --config configs/time_ablation/random_nontime_control.toml
.venv-main/bin/python -P scripts/time_ablation_tables.py --expected docs/time_ablation_cells.csv --rtol 0.01
```

The last command writes to `outputs/time_ablation/tables/` the rows of the report's tables and
`cells.csv`, every result they read, then compares the results with the reference values:

| File | Table of the report | From |
|---|---|---|
| `tab_delta.tex` | change in test error per dataset and arm | `study.toml` |
| `tab_key.tex` | test error, and Seldon's gap to the best tree | `study.toml` |
| `tab_random.tex` | time columns against as many columns drawn at random | the time rows from `study.toml`, the random rows from the two controls, each against the `base` of its own run |
| `tab_raw.tex` | appendix: mean test error per dataset, arm and model | `study.toml` |

`docs/time_ablation_cells.csv` holds the 966 reference results. On another GPU model the in-context
models' errors move by floating-point rounding, hence `--rtol`; on an L4 the comparison can be exact
(`--rtol 0`).

The reference results were computed in several runs and then gathered into the three output
directories; the `provenance` column of `results.csv` and `cells.csv` names the run of each. They differ
from a fresh run of the configurations in three ways:

- XGBoost on hotel_booking, sberbank and garments, and both trees of `random_control.toml`, ran with
  xgboost-cpu 3.2.0 instead of the 3.1.3 of the lock file. The two versions give the same base errors on
  these datasets; their arms were not rerun with 3.1.3.
- Seldon and Seldon-Mini on sberbank in the two random controls ran through TabArena's bagged protocol
  (8 inner folds and the refit) instead of the single fit. On sberbank's `base`, `no_both` and `no_time`
  the two protocols agree within 0.002%, and each random change is taken against the `base` of the same
  protocol.
- The tree runs logged the columns each arm dropped (`logs/columns_*.jsonl`); they are the columns the
  current code drops on the same splits.

`report --hosted` compares the `base` arm with the hosted BeyondArena results. In the reference run,
180 of the 189 `base` cells are within 0.25% of them and 109 are equal. The exceptions are TabICLv2 on
hotel_booking (-1.5%, -5.5% and +2.7% on the three splits) and XGBoost on anes_voting, kick and
mercedes_benz (at most 0.53%).
