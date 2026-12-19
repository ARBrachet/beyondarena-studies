# A study of TFMs on temporal tabular data

This repo presents controlled experiments on tabular models on temporal tabular datasets, run with BeyondArena's own preprocessing and protocols, on BeyondArena's datasets or on synthetic datasets curated the same way.

| Study | Question | Guide |
|---|---|---|
| time ablation | how much of each model's error on BeyondArena's temporal splits comes from the time columns | [docs/time_ablation.md](docs/time_ablation.md) |
| synthetic | the same pipeline on synthetic datasets, curated by Data Foundry | [docs/synthetic.md](docs/synthetic.md) |
| temporal priors | which temporal properties (trend, cycle, serial dependence, smoothness, structural change) make the models struggle, and how the representation of time changes that | [docs/temporal_priors.md](docs/temporal_priors.md) |

## How a study runs

A study is a TOML configuration: a grid of datasets, arms, models, outer splits and seeds. Each cell
goes through four steps.

1. Data (`data/`): the task, its outer train/test splits and its validation metadata, from the
   `TabArena/BeyondArena` Data Foundry release or from a synthetic dataset.
2. Arm (`arms/`): one controlled change to the features, added as the last stage of TabArena's
   preprocessing, so the outer splits and the inner validation folds stay the benchmark's. `base`
   changes nothing.
3. Protocol (`pipeline/`): XGBoost and LightGBM run the benchmark's bagged protocol (inner folds, a bag
   of fold models, the refit). The other models (Seldon, Seldon-Mini, Kumo-Tabular,
   Kumo-Tabular-Small, TabICLv2, RealMLP, and the TrainMean and Linear baselines) are fit once on the
   full training split, which is the benchmark's refit model without the fold models. For the
   in-context models this gives the benchmark's test error to about 2%.
4. Analysis (`analysis/`): every arm is compared with `base` on the same model, dataset, split and seed.

The metric is the benchmark's, and lower is better: RMSE for regression, 1 - ROC AUC for binary
classification, log loss for multiclass.

## Install

Two Python 3.11 environments are needed, because TabArena's Kumo wrapper pins `structured-data-models`
at a git commit while Seldon's `neuralk-oss` requires its 0.2.1 release. `kumo` runs Kumo-Tabular and
Kumo-Tabular-Small; `main` runs everything else. The lock files pin every package of the reference
runs, TabArena included (commit `b43f4990` of `autogluon/tabarena`). With [uv](https://docs.astral.sh/uv/):

```bash
for env in main kumo; do
  uv venv .venv-$env --python 3.11
  uv pip install --python .venv-$env -r envs/$env.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    --prerelease=allow
  uv pip install --python .venv-$env --no-deps -e .
  uv pip install --python .venv-$env pytest ruff   # tests and lint only
done
```

On another CUDA version or platform, install torch 2.8.0 for it, then the direct requirements of
`envs/main.txt` and `envs/kumo.txt`.

Seldon and Seldon-Mini are gated on Hugging Face: accept the license on
[Neuralk-AI/seldon](https://huggingface.co/Neuralk-AI/seldon) and
[Neuralk-AI/seldon-mini](https://huggingface.co/Neuralk-AI/seldon-mini), then run `hf auth login` (or
set `HF_TOKEN`). The other weights and the BeyondArena tasks download on first use and are cached.

## Quick start

```bash
source .venv-main/bin/activate        # Windows: .venv-main\Scripts\activate
beyondarena-studies run    --config configs/time_ablation/smoke.toml
beyondarena-studies report --config configs/time_ablation/smoke.toml
```

This fits Seldon-Mini and LightGBM on one dataset and one split in a few minutes, and writes
`outputs/time_ablation/smoke/report.md`.

## Configurations

| Configuration | Use |
|---|---|
| `time_ablation/smoke.toml` | check the install end to end |
| `time_ablation/study.toml` | the time-ablation study: 9 datasets, for a 24 GB GPU and 47 GB of RAM (8 GB settings in its comments) |
| `time_ablation/random_control.toml`, `random_nontime_control.toml` | its random-removal controls |
| `temporal_priors/smoke.toml`, `smoke_b.toml` | check the temporal-priors pipeline (Experiments A and B) in a few minutes |
| `temporal_priors/exp_a.toml` | Experiment A: 70 synthetic datasets, 7 temporal priors, on one L4 |
| `temporal_priors/exp_b.toml` | Experiment B: A's trend and seasonal series under six representations of time |

The comments in each file explain its choices.

## Run

Each study runs in two passes: the main environment fits everything but the Kumo models, then the Kumo
environment fits those from the same feature tables. `report` writes `results.csv` (and `datasets.csv`
for a synthetic study) and `report.md`; `figures` draws from them.

```bash
MAIN=.venv-main/bin/beyondarena-studies   # Windows: .venv-main/Scripts/beyondarena-studies
KUMO=.venv-kumo/bin/beyondarena-studies   # Windows: .venv-kumo/Scripts/beyondarena-studies
```

Time ablation, the study (9 BeyondArena temporal datasets, arms `base`, `no_both`, `no_time`):

```bash
C=configs/time_ablation/study.toml
$MAIN run        --config $C            # tasks, feature tables, XGBoost, LightGBM, Seldon, Seldon-Mini, TabICLv2
$KUMO fit-single --config $C            # Kumo-Tabular, Kumo-Tabular-Small
$MAIN report     --config $C --hosted   # report.md, with the base arm checked against the hosted results
```

Time ablation, random-removal control (as many columns as `no_both` and `no_time` remove, drawn from
every column, on mercedes_benz, sberbank and hotel_booking):

```bash
C=configs/time_ablation/random_control.toml
$MAIN run        --config $C
$KUMO fit-single --config $C
$MAIN report     --config $C --hosted
```

Time ablation, random-removal control drawn from the non-time columns only (sberbank, Seldon and
Seldon-Mini, so no Kumo pass):

```bash
C=configs/time_ablation/random_nontime_control.toml
$MAIN run    --config $C
$MAIN report --config $C
```

Temporal priors, Experiment A (70 synthetic datasets: 7 priors, 2 sizes, 5 realizations):

```bash
C=configs/temporal_priors/exp_a.toml
$MAIN run        --config $C   # builds the synthetic tasks, then fits as above
$KUMO fit-single --config $C
$MAIN report     --config $C   # results.csv, datasets.csv, report.md
$MAIN figures    --config $C   # figures/*.png
```

Temporal priors, Experiment B (A's trend and seasonal series under six representations of time):

```bash
C=configs/temporal_priors/exp_b.toml
$MAIN run        --config $C
$KUMO fit-single --config $C
$MAIN report     --config $C
$MAIN figures    --config $C
```

To check a machine first, run the same commands on a smoke configuration, a few minutes each:
`time_ablation/smoke.toml`, `temporal_priors/smoke.toml` (Experiment A) and `temporal_priors/smoke_b.toml`
(Experiment B).

### Step by step

`run` chains the first four steps below. Run them one by one to split CPU and GPU work, or to inspect a
step:

```bash
$MAIN plan       --config $C   # cells done, to run, and skipped (with the reason)
$MAIN prepare    --config $C   # download (BeyondArena) or build (synthetic) the tasks
$MAIN export     --config $C   # feature tables per dataset, arm and split (CPU)
$MAIN fit-bagged --config $C   # XGBoost and LightGBM (CPU)
$MAIN fit-single --config $C   # the single-fit models of the main environment (GPU)
$KUMO fit-single --config $C   # Kumo-Tabular, Kumo-Tabular-Small (GPU)
$MAIN report     --config $C   # --hosted: compare with the hosted results (BeyondArena tasks only)
$MAIN figures    --config $C   # temporal priors only
```

- Each model runs in its own environment only; the other environment's models are left for it.
- Every step skips the work already on disk, so a stopped step resumes where it stopped.
- Failed single fits go to `single_fit/failures.jsonl`; `--retry-failed` runs them again.
- Single fits run one at a time on the GPU. `--models`, `--datasets` and `--arms` select a subset.

## Outputs

Under the configuration's `output_dir` (ignored by git):

| Path | Content |
|---|---|
| `tasks/` | the synthetic tasks and their `manifest.json` (synthetic source only) |
| `features/<dataset>/<arm>/<split>/` | the preprocessed tables the single-fit models read |
| `single_fit/<model>/<dataset>/<arm>/<split>_seed<k>.json` | test error, timings, peak GPU memory, settings (`.npy`: predictions) |
| `bagged/<arm>/` | TabArena's experiment folder of the bagged run |
| `logs/columns_*.jsonl` | what each arm's stage dropped or shuffled, per fit |
| `results.csv` | every result, one row per model, dataset, arm, split and seed |
| `datasets.csv` | what each synthetic dataset's generator drew (synthetic source only) |
| `report.md` | coverage, change vs `base` per arm, gap to XGBoost, check against the hosted results |

## Reproducibility

The outer splits are fixed row indices shipped with the tasks. Seed 0 is the benchmark's seed: each
wrapper keeps its default `random_state`, so `base` reproduces the hosted BeyondArena results
(`report --hosted` measures the gap). Other seeds set
`random_state` for the single fits; the bagged protocol runs seed 0 only.

A rebuilt feature table is identical, and a rerun bagged tree gives the same error to the last digit.
On the same GPU model, the in-context models repeat to four or five digits, and RealMLP to the last
digit with deterministic CUDA kernels (`deterministic_training`, on by default; without them, reruns of
one mercedes split ranged from RMSE 8.79 to 9.68). Results differ between a CPU and a GPU and between
GPU models, so compare arms within one machine.

The `[hardware]` table holds the settings that keep a job inside a smaller machine. They change how
much memory a job holds at once, not its predictions, and each result records the ones it used.

| Setting | What it does | Effect on the error (largest difference on the check cells) |
|---|---|---|
| `gpu_memory_fraction` | caps torch's GPU allocator; a job that needs more fails instead of spilling into shared memory | none |
| `kumo_kv_cache = false` | Kumo keeps the training rows instead of their key/value cache (10 GB or more of pinned RAM) | up to 2e-4 |
| `kumo_one_member_at_a_time` | Kumo fits its ensemble members one at a time | none |
| `seldon_low_memory` | Seldon runs one ensemble member at a time, test rows in chunks, with a capped context cache | up to 6e-5 |
| `tabicl_cpu_offload_fraction` | caps the RAM TabICLv2 offloads embeddings to; past it they go to disk, same dtype | none |
| `autogluon_memory_ratio` | AutoGluon's memory guard for the single fits | none |

TabArena results files (`results.pkl`) are read with a restricted unpickler, so reading a results
folder someone shared cannot run code.

## Code

```
src/beyondarena_studies/
  config.py             the TOML configuration
  cli.py                the beyondarena-studies command
  data/                 data sources: task.py (interface), beyondarena.py, synthetic.py
  arms/                 base.py (what an arm is), stage.py (installing it), registry.py (names)
  pipeline/             models.py, features.py, single_fit.py, bagged.py, gpu.py
  analysis/             results.py, effects.py, report.py
  studies/
    time_ablation/      arms.py, stage.py, diagnostics.py
    synthetic/          generators/ (one module per family of synthetic datasets)
    temporal_priors/    priors.py, design.py, summaries.py, figures.py
configs/<study>/        configurations
envs/                   direct requirements and lock files of the two environments
scripts/verify_arms.py  checks on a run's feature tables that each time arm changes only the time columns
docs/                   one guide per study
tests/                  pytest; the TabArena and Data Foundry tests need one of the two environments
```

To add an arm, subclass `arms.base.Arm` in your study and add it to `arms/registry.py`. To add a
model, add a `ModelSpec` to `pipeline/models.py` that points at its TabArena wrapper. To add a
synthetic dataset, see [docs/synthetic.md](docs/synthetic.md).

Before a commit: `ruff format . && ruff check . && pytest`.

## License

MIT, see [LICENSE](LICENSE).
