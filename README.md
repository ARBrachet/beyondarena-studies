# beyondarena-studies

Controlled experiments on tabular models, run with BeyondArena's own preprocessing and protocols, on
BeyondArena's datasets or on synthetic datasets curated the same way.

| Study | Question | Guide |
|---|---|---|
| time ablation | how much of each model's error on BeyondArena's temporal splits comes from the time columns | [docs/time_ablation.md](docs/time_ablation.md) |
| synthetic | the same pipeline on generated datasets, curated by Data Foundry | [docs/synthetic.md](docs/synthetic.md) |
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
| `time_ablation/default.toml` | the study on its 5 datasets, for a 24 GB GPU and 64 GB of RAM |
| `time_ablation/l4_24gb.toml` | the study on 9 datasets, as run on one NVIDIA L4 (24 GB GPU, 47 GB of RAM) |
| `time_ablation/l4_24gb_sberbank95.toml` | sberbank's `no_time` arm without the full list of 95 proxy columns |
| `time_ablation/laptop_8gb.toml` | the first reference run, on an 8 GB laptop GPU, with memory limits and skipped cells |
| `temporal_priors/smoke.toml`, `smoke_b.toml` | check the temporal-priors pipeline (Experiments A and B) in a few minutes |
| `temporal_priors/exp_a_l4.toml` | Experiment A: 70 synthetic datasets, 7 temporal priors, on one L4 |
| `temporal_priors/exp_b_l4.toml` | Experiment B: A's trend and seasonal series under six representations of time |

The comments in each file explain its choices.

## Run

```bash
C=configs/time_ablation/default.toml
beyondarena-studies plan       --config $C   # cells done, to run, and skipped (with the reason)
beyondarena-studies prepare    --config $C   # download (BeyondArena) or build (synthetic) the tasks
beyondarena-studies export     --config $C   # feature tables per dataset, arm and split (CPU)
beyondarena-studies fit-bagged --config $C   # XGBoost and LightGBM (CPU)
beyondarena-studies fit-single --config $C   # Seldon, Seldon-Mini, TabICLv2, RealMLP (GPU)
.venv-kumo/bin/beyondarena-studies fit-single --config $C   # Kumo-Tabular, Kumo-Tabular-Small (GPU)
beyondarena-studies report     --config $C --hosted         # report.md; --hosted: BeyondArena tasks only
beyondarena-studies figures    --config $C                  # temporal priors only: figures/*.png
```

- `run` chains `prepare`, `export`, `fit-bagged` and `fit-single` in the current environment.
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

Which cells of a reference run used which setting is in the configuration's comments and in
[docs/time_ablation.md](docs/time_ablation.md).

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
