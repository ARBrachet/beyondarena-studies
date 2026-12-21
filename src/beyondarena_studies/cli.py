"""Command line: ``beyondarena-studies <step> --config configs/<study>/<name>.toml``.

Steps, in the order a study runs them:

  plan        print the cells of the study: done, to run, and skipped by a rule
  prepare     build the synthetic tasks (download the BeyondArena tasks for the release)
  export      preprocess every (dataset, arm, split) into a feature table (CPU)
  fit-bagged  XGBoost and LightGBM under the bagged benchmark protocol (CPU)
  fit-single  the single-fit models, one GPU job at a time; each environment runs its own models
  run         prepare, export, fit-bagged, then fit-single, in this environment
  collect     gather every result into <output_dir>/results.csv
  report      collect, then write <output_dir>/report.md (--hosted: check against BeyondArena's results)
  figures     the temporal priors study's figures, from results.csv and datasets.csv, into <output_dir>/figures
  diagnose    time ranges, date-determined columns and label rates per month of the raw splits

Every step skips the work already on disk, so a stopped step resumes where it stopped.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from beyondarena_studies.config import ExperimentConfig, load_config
from beyondarena_studies.util import log, short_name


def cmd_plan(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.analysis.results import collect
    from beyondarena_studies.pipeline.models import ALL_MODELS
    from beyondarena_studies.pipeline.single_fit import model_cells

    results = collect(config)
    done_cells = set(zip(results.model, results.dataset, results.arm, results.split, results.seed, strict=True))
    for model in [*config.single_fit_models, *config.bagged_models]:
        cells = model_cells(config, model)
        done = {c for c in cells if (c.model, c.dataset, c.arm, str(c.split), c.seed) in done_cells}
        reasons = Counter(config.skip_reason(c.model, c.dataset, c.arm, c.split) for c in cells if c not in done)
        to_run = reasons.pop(None, 0)
        spec = ALL_MODELS[model]
        print(
            f"{model:<20} env {spec.environment:<5} {len(cells):>4} cells: {len(done):>3} done, "
            f"{to_run:>3} to run, {sum(reasons.values()):>3} skipped"
        )
        for reason, n in reasons.items():
            print(f"{'':<26}{n:>4} skipped: {reason}")


def cmd_prepare(config: ExperimentConfig, args: argparse.Namespace) -> None:
    source = config.task_source()
    datasets = list(getattr(args, "datasets", None) or config.datasets)
    source.prepare(datasets)
    for dataset in datasets:  # loading a BeyondArena task downloads and caches it
        task = source.load(dataset)
        log(f"{short_name(dataset)}: {task.problem_type}, metric {task.eval_metric}")


def cmd_export(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.pipeline.features import export_features

    source = config.task_source()
    for dataset in args.datasets or config.datasets:
        task = source.load(dataset)
        for arm in config.arms:
            if not config.arm_applies(arm, dataset):
                continue
            for split in config.splits:
                out = export_features(
                    task,
                    arm,
                    split,
                    config.features_dir,
                    shuffle_features=config.shuffle_features,
                    log_path=config.logs_dir / "columns_export.jsonl",
                )
                log(f"export {short_name(dataset)} {arm} {split}: {out}")


def cmd_fit_single(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.pipeline.single_fit import run_single_fits

    run_single_fits(config, args.models, retry_failed=args.retry_failed, datasets=args.datasets, arms=args.arms)


def cmd_fit_bagged(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.pipeline.bagged import run_bagged

    run_bagged(config, args.models, args.arms, hide_gpu_for_cpu_models=args.command == "fit-bagged")


def cmd_run(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.pipeline.models import BAGGED_MODELS

    args.datasets, args.arms = None, None
    cmd_prepare(config, args)
    cmd_export(config, args)
    if all(BAGGED_MODELS[m].runs_here() for m in config.bagged_models):
        args.models = None
        cmd_fit_bagged(config, args)
    args.models, args.retry_failed, args.datasets, args.arms = None, False, None, None
    cmd_fit_single(config, args)


def cmd_collect(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.analysis.results import write_results

    log(f"results: {write_results(config)}")


def cmd_report(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from beyondarena_studies.analysis.report import write_report
    from beyondarena_studies.analysis.results import collect, write_results

    results = collect(config)
    log(f"results: {write_results(config, results)}")
    hosted = None
    if args.hosted:
        if config.source != "beyondarena":
            raise SystemExit("--hosted compares with BeyondArena's results: it needs source = 'beyondarena'")
        from tabarena.contexts import BeyondArenaContext

        hosted = BeyondArenaContext().load_results(download_results="auto")
    log(f"report: {write_report(config, results, hosted)}")


def cmd_figures(config: ExperimentConfig, args: argparse.Namespace) -> None:
    import pandas as pd

    from beyondarena_studies.studies.temporal_priors.figures import write_figures

    if config.source != "synthetic":
        raise SystemExit("figures draws the temporal priors study: it needs source = 'synthetic'")
    tables = {name: config.output_dir / f"{name}.csv" for name in ("results", "datasets")}
    missing = [str(path) for path in tables.values() if not path.exists()]
    if missing:
        raise SystemExit(f"figures reads what collect writes; run collect first (missing: {', '.join(missing)})")
    results, datasets = (pd.read_csv(path) for path in tables.values())
    truth_dir = config.task_source().truth_dir
    for path in write_figures(
        results, datasets, truth_dir if truth_dir.exists() else None, config.output_dir / "figures"
    ):
        log(f"figure: {path}")


def cmd_diagnose(config: ExperimentConfig, args: argparse.Namespace) -> None:
    import pandas as pd

    from beyondarena_studies.studies.time_ablation import diagnostics

    source = config.task_source()
    out = config.output_dir / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    ranges = []
    for dataset in args.datasets or config.datasets:
        task = source.load(dataset)
        name = short_name(dataset)
        for split in config.splits:
            ranges.append(diagnostics.time_range(task, split))
        first = config.splits[0]
        has_date = len(ranges[-1]) > 0
        if has_date:
            columns = diagnostics.date_determined_columns_of_split(task, first)
            (out / f"{name}_date_determined_columns.txt").write_text("\n".join(columns) + "\n")
            log(f"{name}: {len(columns)} columns with one value per timestamp")
        if has_date and task.problem_type == "binary":
            for split in config.splits:
                diagnostics.label_rate_by_month(task, split).to_csv(out / f"{name}_label_rate_{split}.csv", index=False)
    table = pd.concat(ranges, ignore_index=True)
    table.to_csv(out / "time_range.csv", index=False)
    print(table.to_string(index=False))
    log(f"diagnostics: {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beyondarena-studies", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True, type=Path, help="a TOML file of configs/<study>/")
        p.set_defaults(handler=handler)
        return p

    add("plan", cmd_plan, "list the cells of the study")
    p = add("prepare", cmd_prepare, "build or download the tasks")
    p.add_argument("--datasets", nargs="+", help="a subset of the config's datasets")
    p = add("export", cmd_export, "preprocess the feature tables")
    p.add_argument("--datasets", nargs="+", help="a subset of the config's datasets")
    p = add("fit-single", cmd_fit_single, "run the single-fit models installed in this environment")
    p.add_argument("--models", nargs="+", help="a subset of the config's single-fit models")
    p.add_argument("--retry-failed", action="store_true", help="retry the cells listed in failures.jsonl")
    p.add_argument("--datasets", nargs="+", help="a subset of the config's datasets, run in this order")
    p.add_argument("--arms", nargs="+", help="a subset of the config's arms, run in this order")
    p = add("fit-bagged", cmd_fit_bagged, "run the bagged models")
    p.add_argument("--models", nargs="+", help="a subset of the config's bagged models")
    p.add_argument("--arms", nargs="+", help="a subset of the config's arms")
    add("run", cmd_run, "export, fit-bagged and fit-single in this environment")
    add("collect", cmd_collect, "write results.csv")
    p = add("report", cmd_report, "write report.md")
    p.add_argument("--hosted", action="store_true", help="compare the base arm with the hosted BeyondArena results")
    add("figures", cmd_figures, "draw the temporal priors figures")
    p = add("diagnose", cmd_diagnose, "check the raw splits")
    p.add_argument("--datasets", nargs="+", help="a subset of the config's datasets")
    return parser


# Steps that do CPU work only. Run alone, they hide the GPU so that torch (text embeddings, warm-up)
# stays off a card a single-fit job may be using. ``run`` hides nothing: its own single fits need the card.
CPU_STEPS = {"prepare", "export", "diagnose"}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.command in CPU_STEPS:
        from beyondarena_studies.pipeline.gpu import hide_gpu

        hide_gpu()
    args.handler(config, args)
