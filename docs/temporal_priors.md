# Temporal priors

Tabular foundation models rank lower on BeyondArena's temporal splits than on its IID splits, and the
time-ablation study (`docs/time_ablation.md`) showed that part of it comes from the time columns. This
study asks which temporal properties are behind it, on synthetic tasks where the property is known and
controlled: a trend to extrapolate, a cycle, serial dependence, smoothness, a structural change. It
asks:

1. How well do models learn and extrapolate each temporal pattern?
2. How sensitive are they to the scale, origin and resolution of the time axis? (the time-column study)
3. How sensitive are they to the representation of time? (the time-column study, and the arms)
4. How much do they use the time information at all? (the arms)

Code: `src/beyondarena_studies/studies/temporal_priors/` (priors and design) and
`src/beyondarena_studies/studies/synthetic/generators/temporal_priors.py` (the Data Foundry definitions).
Configurations: `configs/temporal_priors/`.

## Using the benchmark

The benchmark is a set of synthetic temporal regression datasets, each built to hold one temporal
property, and a protocol that fits every model with and without the time columns on the benchmark's
expanding windows. The pattern study (`patterns.toml`) covers 7 priors (70 datasets); the time-column study
(`time_columns.toml`) writes its trend and seasonal series with six time columns (110 datasets). Install the two environments first (README, "Install").

### 1. Check the install

```bash
MAIN=.venv-main/bin/beyondarena-studies   # Windows: .venv-main/Scripts/beyondarena-studies
KUMO=.venv-kumo/bin/beyondarena-studies
C=configs/temporal_priors/smoke.toml
$MAIN run --config $C && $KUMO fit-single --config $C && $MAIN report --config $C
```

A few minutes on a GPU: two tiny datasets, one split, both arms and five models.

### 2. Run the two studies

```bash
for c in patterns time_columns; do
  C=configs/temporal_priors/$c.toml
  $MAIN run        --config $C   # builds the datasets, then fits every model but the Kumo ones
  $KUMO fit-single --config $C   # Kumo-Tabular, Kumo-Tabular-Small
  $MAIN report     --config $C   # results.csv, datasets.csv, report.md
  $MAIN figures    --config $C   # figures/*.png
done
```

On one NVIDIA L4 (24 GB), 8 CPUs and 47 GB of RAM, the model fits take about one hour for the pattern
study (3,780 fits) and three for the time-column study (5,940 fits). Every step skips the work already on disk, so a
stopped run resumes where it stopped; `$MAIN plan --config $C` shows what is done and what is left.

### 3. Evaluate

| Output (under `outputs/temporal_priors/<study>/`) | Content |
|---|---|
| `results.csv` | one row per model, dataset, arm (`base`: with time, `no_both`: without) and split: `metric_error` (RMSE), fit and predict times |
| `datasets.csv` | one row per dataset: its design, the parameters it drew, and `<split>_oracle_rmse`, the error of a model that knows the noise-free target |
| `report.md` | coverage, change in error per arm, gap to XGBoost |
| `figures/` | the figures described under "Figures" below |

The report's tables are rebuilt from the two studies:

```bash
.venv-main/bin/python -P scripts/temporal_priors_tables.py
```

It writes to `outputs/temporal_priors/tables/` the rows of three tables: `tab_error.tex` (each model's
RMSE over the oracle's, with time; 1.00 is perfect), `tab_time.tex` (RMSE without time over RMSE with
time, per prior; above 1, time helped) and `tab_representation.tex` (the same ratio per time column,
time-column study). A ratio is a geometric mean over datasets, in bold when its 95% bootstrap interval, which
resamples datasets, excludes 1. With `--expected <folder>` (holding `patterns/results.csv` and
`time_columns/results.csv` of another run), the script also compares the results with that run.
On the same GPU model the comparison can be exact; on another, the in-context models' errors move by
floating-point rounding (`--rtol 0.01`).

### 4. Evaluate another model

In the pipeline: add a `ModelSpec` with the model's TabArena wrapper to `SINGLE_FIT_MODELS` in
`src/beyondarena_studies/pipeline/models.py`, add its name to `single_fit_models` in a copy of
`patterns.toml`, and run that copy as above. The model then gets BeyondArena's preprocessing, the same rows,
splits and arms as the others, and its rows in every table.

Outside the pipeline, a dataset is a pandas frame, deterministic given its design:

```python
from beyondarena_studies.studies.synthetic.generators.temporal_priors import PATTERN_STUDY

design = next(d for d in PATTERN_STUDY if d.name.startswith("tp_season_tiny_r0_hour"))
data = design.build()   # data.frame: date, x1, x2, x3, y; data.record: the parameters drawn
for w in design.windows():   # r0f0 (newest), r1f0, r2f0
    train, test = data.frame.iloc[: w.train_stop], data.frame.iloc[w.test_start : w.test_stop]
    oracle_rmse = data.record["summary"][f"{w.split}_oracle_rmse"]
```

This skips BeyondArena's preprocessing (its encoding of `date`), so errors are comparable with the
benchmark's only for a model that encodes the date the same way.

### 5. Parameters and variants

Each dataset is a `Design` (`studies/temporal_priors/design.py`); its fields are the benchmark's
parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `prior` | | the temporal pattern of the latent series and the distributions of its parameters (`priors.py`; ranges in the table under "A dataset") |
| `size` | `tiny`, `small` | rows kept and test window length (`SIZES`; table under "Splits and sizes") |
| `realization` | 0 to 4 | index of the draw; realization r takes the r-th slice of `kept_fraction` |
| `time_axis` | `hour` | how the time column is written (`TIME_AXES`; table under "The time-column study") |
| `n_realizations` | 5 | number of draws per prior and size |
| `n_covariates` | 3 | covariate series `x1 ... xK` next to the target |
| `mixing` | 0.5 | how much each observed series mixes the other latent series (0: independent, 1: fully mixed) |
| `kept_fraction` | 0.05 to 0.9 | share of the regular grid kept as rows: sparse to dense observation |
| `snr` | 2 to 20, log scale | signal-to-noise ratio of the observation noise, one per dataset |
| `gap` | 0 | rows left out between training and test |
| `study_seed` | 20261218 | root of every random stream |
| `prefix` | `tp` | first part of the dataset names; a variant takes its own |

A variant is a new tuple of designs in
`src/beyondarena_studies/studies/synthetic/generators/temporal_priors.py`, added to `GRID`, with its own
`prefix`. For example, the pattern study's priors with independent series:

```python
INDEPENDENT_STUDY = tuple(
    Design(prior, SIZES[size], realization, mixing=0.0, prefix="tpind")
    for prior in PRIORS for size in ("tiny", "small") for realization in range(5)
)
GRID = PATTERN_STUDY + TIME_COLUMN_STUDY + INDEPENDENT_STUDY
```

Its configuration, a copy of `patterns.toml` with its own `name` and `output_dir`, selects
`datasets = ["tpind_*"]`. The prefix keeps the variant out of the dataset globs of `patterns.toml` and
`time_columns.toml` (`tp_*_hour_*`), and the variant keeps the rows and latent series of the pattern study: every random stream is seeded from
the prior, size and realization, not from the other parameters. A changed parameter also changes the hash
at the end of the name. After a code change that changes what an existing design generates, bump
`GENERATOR_VERSION` in `design.py`.

## A dataset

Each dataset is one realization of one prior, built in seven steps (`design.py`):

1. A regular grid `i = 0, ..., N - 1` and a kept fraction `p`, with `N = n_kept / p`. The five
   realizations of a prior spread `p` over 5% to 90% on a log scale, one slice each, from sparse to
   dense observation.
2. `n_kept` grid points drawn at random, without replacement: the dataset's rows, irregularly spaced.
3. `K + 1 = 4` latent series drawn from the prior, each with its own parameters and innovations, on
   the whole grid.
4. Mixing, `clean = M @ latents` with `M = (1 - m) I + m W` and `m = 0.5`: each observed series is
   half its own latent and half a random combination of all of them.
5. Gaussian observation noise, with standard deviation `sd(clean series) / sqrt(snr)`, `snr` drawn
   from 2 to 20 on a log scale.
6. One observed series, drawn at random, is the target `y`; the others are the covariates `x1`, `x2`,
   `x3`, known at each row's time.
7. Time values from the time axis alone: `origin + i * interval` for a date axis (hourly from
   2020-01-01 in the pattern study), `offset + scale * i` for a numeric one (time-column study).

| Prior | Latent series | Property | Controls |
|---|---|---|---|
| `const` | `level` | stationary baseline | |
| `trend` | `level + rise * u` | linear extrapolation | `rise` over the series, 1 to 5 in magnitude |
| `season` | `level + A sin(2 pi cycles u + phase)` | periodicity, phase extrapolation | `cycles` 2 to 30, `A` 0.5 to 2 |
| `ar` | `x(i) = rho x(i-1) + e(i)`, stationary | serial dependence | `rho` 0.9 to 0.995 per grid step |
| `gp` | Gaussian process, RBF kernel | smoothness, temporal covariance | length scale 2% to 20% of the series |
| `shift_train` | `level + shift 1(i >= c)` | structural change seen in training | `shift` 1 to 3, `c` in the training range |
| `shift_test` | the same | structural change in the test window | `c` inside the oldest test window |

`u = i / (N - 1)` is the position in the series, so `p` changes how densely a series is observed but
not how many cycles or how much rise it holds. Each record gives the parameters per grid step too (a
trend's `slope_per_step`, a cycle's `period_steps`), which is how they map to `y(i) = a*i + b` and
`sin(2*pi*i/P + phi)`. The AR coefficient is per grid step: neighbouring rows, `1/p` steps apart on
average, correlate about `rho**(1/p)`. The Gaussian process is drawn with 1,000 random Fourier features,
since an exact draw would factor an N x N matrix with N up to 130,000.

The level shift's change point is shared by the four series. In `shift_test` it falls between 10% and
50% of the oldest test window (split `r2f0`), which then holds a change its training rows never saw; the
newer splits train on that window and see the change through a few rows (`post_shift_train_rows`). A
change in the test window cannot be learned from the training rows of that split, so read `shift_test`
on `r2f0` as a measure of how a model reacts to a change it cannot know about, not as a defect.

The covariates come from the same prior as the target, so they can carry time themselves: under `trend`,
each covariate is a monotone function of time plus noise, and a model without the time column can still
recover it. How much they carry depends on the prior and on the mixing.

## Splits and sizes

Each dataset is sorted by time, and its last rows are cut into three consecutive test windows of `w`
rows (`TemporalSplits(window=w, unit="rows", n_windows=3)`). A split tests on one window and trains on
every row before it, so the training set grows by one window from the oldest split to the newest. For a
tiny dataset (800 rows, `w` = 100):

| Split | Training rows | Test rows |
|---|---|---|
| `r2f0` (oldest) | 1 to 500 | 501 to 600 |
| `r1f0` | 1 to 600 | 601 to 700 |
| `r0f0` (newest) | 1 to 700 | 701 to 800 |

The windows are counted in rows, not in calendar time, so every time axis of a series splits the same
rows the same way. Data Foundry curates every dataset (`SyntheticDataset`): its time column, its splits,
and its checks, which `prepare` runs and which a dataset must pass.

| Size | Rows kept | Window (test rows per split) | Training rows `r0f0` / `r1f0` / `r2f0` | BeyondArena bucket |
|---|---|---|---|---|
| tiny | 800 | 100 | 700 / 600 / 500 | tiny (101 to 1,000) |
| small | 6,500 | 500 | 6,000 / 5,500 / 5,000 | small (1,001 to 10,000) |

The protocol asks for as many windows as an IID split of the same size would get (SPLIT-15); the
definitions accept three, its floor, with the reason in `accepted_check_warnings`.

## Seeds and pairing

Each random step has its own stream: the kept fraction, the kept rows, each latent series' parameters
and innovations, the mixing matrix, the noise level, the noise, the target, the change point. A stream is
seeded from `(study seed, prior family, size, realization, stream name)` with numpy's `SeedSequence` and
PCG64, which draw the same numbers on every machine. No stream depends on the time axis, the mixing
strength or the number of covariates, so two designs that differ in one of them share their rows and
their latent series: the time-column study compares time axes on exactly the rows of the pattern study. Both
level-shift variants share their streams and differ only in the change point.

A dataset's name, `tp_<prior>_<size>_r<k>_<time axis>_<hash>`, ends in a hash of its whole design, so
a change to a distribution gives new names instead of silently new rows. Configurations select names
with patterns (`tp_*_tiny_*`). `GENERATOR_VERSION` in `design.py` goes into the hash too: bump it after
a change to the code that changes what a design generates.

`prepare` writes, next to each task, `truth/<name>.json` (the design, the drawn parameters, the mixing
matrix, the noise, the column map, the splits with their grid indices and the error of a model that knows
the clean target, `oracle_rmse`) and `truth/<name>.parquet` (each row's grid index, timestamp, observed
and clean values). `collect` and `report` write `datasets.csv`, one row per dataset from each record's
summary.

## Arms and models

Arms (`studies/time_ablation/arms.py`): `base`, the benchmark's features (BeyondArena's encoding of the
date: `date_total_seconds`, the year, the circular month, day, hour and weekday, plus the covariates), and
`no_both`, the covariates alone. `no_time` would equal `no_both`: there is no proxy column. On a numeric
time axis the time column is `time_index`, which the benchmark keeps as one number, so `base` holds it and
the covariates.

Models, each with its default config: Seldon, Seldon-Mini, Kumo-Tabular, Kumo-Tabular-Small, TabICLv2 and
RealMLP on one fit of the full training split, as in the time-ablation study; XGBoost and LightGBM under
the benchmark's bagged protocol; and two diagnostic baselines, `TrainMean` (the mean of the training
targets) and `Linear` (TabArena's linear model). Metrics: RMSE, fit and predict times, failures with
their reason (`single_fit/failures.jsonl`).

## Configurations

| Config | For |
|---|---|
| `smoke.toml` | a few minutes: two tiny datasets, one split, both arms, TrainMean, Linear, Seldon-Mini, Kumo-Tabular-Small and LightGBM (run `fit-single` in both environments) |
| `patterns.toml` | the pattern study, sized for an L4 (24 GB GPU): 70 datasets, 3 splits, 2 arms, 9 models (3,780 fits; RealMLP left out for now) |
| `smoke_time_columns.toml` | a few minutes: the tiny seasonal r0 series on the aligned, index and Unix axes, one split, both arms, the five smoke models |
| `time_columns.toml` | the time-column study, sized for an L4 (24 GB GPU): the 110 trend and seasonal datasets (the 20 hourly ones of the pattern study included), 3 splits, 2 arms, 9 models (5,940 fits) |

## Figures

`beyondarena-studies figures --config <config>` reads the `results.csv` and `datasets.csv` that `collect`
writes and draws into `<output_dir>/figures` (`studies/temporal_priors/figures.py`, from the tables of
`summaries.py`):

| Figure | Shows |
|---|---|
| `priors.png` | one realization of each prior (tiny, r0): observed and clean target, test windows, change point |
| `excess_error.png` | RMSE over the oracle's RMSE per model and condition, base arm: median and quartiles |
| `vs_seldon.png` | RMSE relative to Seldon on the same cell, per model and condition, base arm |
| `time_effect.png` | RMSE on `no_both` over RMSE on `base`, per model and condition |
| `representation_*.png` | the last three, with one panel per prior and time axis (results with several time axes) |

The panels are conditions rather than priors: `shift_test` is drawn as two, the split whose training rows
never saw the change (`r2f0`, "shift in test only") and the splits whose last training rows hold it (`r1f0`,
`r0f0`, "shift late in training"). Pooled, the two would read as one wide spread. A ratio is the geometric
mean over datasets of each dataset's mean log ratio over its splits, with a 95% bootstrap interval that
resamples datasets, so the splits of a dataset, which share one series, move together.

When the results hold several time axes, the first four figures use the hourly axis only, so they read
like the pattern study's.

## The time-column study

The time-column study keeps the trend and seasonal series of the pattern study, the same rows, targets and splits, and
changes only their time column (`TIME_AXES` in `design.py`, `TIME_COLUMN_AXES` in the generator module):

| Axis | Time column | One grid step | Priors |
|---|---|---|---|
| `hour` | date from 2020-01-01 (pattern study) | one hour | trend, season |
| `day` | date from 2020-01-01 | one day | trend, season |
| `minute` | date from 2020-01-01 | one minute | trend, season |
| `aligned` | date from 2020-01-01 | one day / `period_steps` | season |
| `index` | `time_index` = `i` | 1 | trend, season |
| `unix` | `time_index` = Unix seconds of the hourly date (its `date_total_seconds` alone) | 3,600 | trend, season |

The seasonal series is the test: on the hourly axis its period (60 to 34,000 hours) matches none of the
calendar features of the encoding, on the aligned axis the period of the target's own latent series is one
day, so the encoded hour carries its phase. The target is a mix of the four latent series (its own weight,
`self_weight_y`, is 0.25 to 0.89), so alignment makes only part of it periodic in the day. The numeric axes
remove the calendar features altogether and leave one number. The trend is the control: any axis carries
its position on the series, so removing time should cost about the same on each.

`period_length` (the aligned axis) needs a seasonal prior; an axis without it keeps the names of
the pattern study, so the 20 hourly datasets of `time_columns.toml` are the pattern study's, refit as a check that the
run reproduces.
