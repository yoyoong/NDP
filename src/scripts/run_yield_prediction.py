"""Train/evaluate prepared random or named splits and summarize each group.

python -m src.scripts.run_yield_prediction --gpu 2
python src/scripts/run_yield_prediction.py --ratios 70:30 50:50 --dry-run
python -m src.scripts.run_yield_prediction --splits all --representation drfp --gpu 2

The default is five independent models per random ratio and one per named
split. Named splits keep their prepared membership fixed.
MAE/RMSE use fractional yields; std uses ddof=0.
Training runs always replace earlier results, including with --resume.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import fcntl
import json
import math
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.splits import read_split_manifest, split_ratio_name
from src.util.artifacts import ROOT, local_path


METRICS = ("r2", "mae", "rmse")
REPRESENTATIONS = ("rxnfp", "drfp", "role_aware_morgan")
REACTANT_SPLITS = ("Halide_Br", "Halide_Cl", "Halide_I", "Pyridyl", "Nonpyridyl")
NAMED_SPLITS = (*REACTANT_SPLITS, "Test1", "Test2", "Test3", "Test4",
                "Plate1", "Plate2", "Plate3", "Plate2_new")
PREPARE_HINT = "Run python -m src.data.prepare_data --config configs/data.yaml first."


def read_yaml(path):
    import yaml

    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return config


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def parse_ratio(value):
    """Accept train:test or train:val:test, as percentages or fractions."""
    try:
        parts = [float(part) for part in value.split(":")]
        if len(parts) == 2:
            parts.insert(1, 0.)
        total = sum(parts)
        if math.isclose(total, 100., abs_tol=1e-9):
            parts = [part / 100 for part in parts]
        split_ratio_name({"data": {"split_method": "random", "random_split_ratios": parts}})
        return parts
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"Invalid ratio {value!r}; use e.g. 70:30 or 70:10:20") from error


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def parse_named_split(value):
    aliases = {name.lower().replace("_", ""): name for name in (*NAMED_SPLITS, "all")}
    key = value.lower().replace("_", "").replace(" ", "").replace("-", "")
    if key not in aliases:
        raise argparse.ArgumentTypeError(f"Unknown split {value!r}; choose from {', '.join(NAMED_SPLITS)}, all")
    return aliases[key]


def named_jobs(names, data_root, dataset, representation, output, start_seed, runs):
    if dataset != "buchwald_hartwig_ahneman":
        raise ValueError("--splits selects Buchwald-Hartwig Ahneman splits; set --dataset buchwald_hartwig_ahneman")
    if "all" in names:
        if len(names) != 1:
            raise ValueError("Use --splits all alone")
        names = NAMED_SPLITS
    jobs = []
    root = data_root / dataset
    for name in dict.fromkeys(names):
        directory = root / name
        # Prefer the official flat layout; retain older reactant OOD directories.
        if not (directory / "split.json").is_file() and name in REACTANT_SPLITS:
            directory = root / "OOD_split_reactants" / name
        hint = ("Run python -m src.data.prepare_buchwald_hartwig_ahneman "
                f"--split-name {name} first.")
        if not (directory / "split.json").is_file():
            raise FileNotFoundError(f"Missing prepared split {name}: {directory}/split.json. {hint}")
        manifest = read_split_manifest(directory)
        definition = manifest["definition"]
        if (definition.get("dataset") != dataset or definition.get("split_method") != "ood"
                or definition.get("split_name", definition.get("ood_tag")) != name
                or definition.get("ood_tag", name) != name):
            raise ValueError(f"Split metadata does not match {dataset}/{name}: {directory}")
        if manifest.get("prepared", {}).get("version") != 1:
            raise ValueError(f"Missing preparation metadata: {directory}. {hint}")
        # OOD caches store train/test only. Yield validation rows come from train at runtime.
        for stage in ("train", "test"):
            for path in (directory / f"{stage}.csv", directory / representation / f"{stage}.pt"):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing {path}. {hint}")
        for repeat, seed in enumerate(range(start_seed, start_seed + runs), 1):
            jobs.append({"split": name, "repeat": repeat, "seed": seed, "split_id": directory.name,
                         "split_identity": manifest["identity"], "frame_fingerprint": manifest["frame_fingerprint"],
                         "data_dir": str(directory.resolve()),
                         "run_dir": str(output / name / f"repeat_{repeat}_seed_{seed}")})
    return jobs


def build_plan(args):
    config = read_yaml(resolve_path(args.config))
    preparation = read_yaml(resolve_path(args.data_config))
    if config.get("diffusion", {}).get("mode") != "yield":
        raise ValueError("Select a yield training config, e.g. configs/yield_predict.yaml")
    data = config.setdefault("data", {})
    template_dir = resolve_path(data["data_dir"]) if data.get("data_dir") else None
    dataset = args.dataset or data.get("dataset")
    if not dataset and template_dir:
        dataset = (template_dir.parent.parent if "_split_" in template_dir.parent.name
                   else template_dir.parent).name
    if not isinstance(dataset, str) or not dataset or Path(dataset).name != dataset or dataset in {".", ".."}:
        raise ValueError("Set --dataset to a prepared dataset name")
    representation = args.representation or data.get("representation", "rxnfp")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    if args.data_root:
        data_root = resolve_path(args.data_root)
    elif template_dir:
        dataset_dir = template_dir.parent.parent if "_split_" in template_dir.parent.name else template_dir.parent
        data_root = dataset_dir.parent
    else:
        data_root = resolve_path(config.get("paths", {}).get("data_root", "data"))
    category = "ndp_named_splits" if args.splits else "ndp_random_splits"
    output = local_path(resolve_path(args.output_dir or f"outputs/{category}/{dataset}/{representation}"))
    start_seed = args.start_seed if args.start_seed is not None else int(preparation.get("seed", 42))
    if start_seed < 0 or start_seed + args.runs > 2**32:
        raise ValueError("Split/training seeds must be in [0, 2**32)")
    if args.splits:
        jobs = named_jobs(args.splits, data_root, dataset, representation, output, start_seed, args.runs)
    else:
        jobs = random_jobs(args, preparation, data_root, dataset, representation, output, start_seed)

    data.update(representation=representation, use_context=False, context_type="count", context_num=[0], min_context=0)
    data.pop("context_percentages",None)
    config.setdefault("training", {})["validation_context_num"] = [0]
    config["training"].pop("validation_context_percentages",None)
    config.setdefault("evaluation", {})["finetune"] = False
    if args.max_epochs is not None:
        config["training"]["max_epochs"] = args.max_epochs
    for key in ("num_samples", "sampling_steps", "repeats"):
        value = getattr(args, "evaluation_repeats" if key == "repeats" else key)
        if value is not None:
            config["evaluation"][key] = value
    plan = {"version": 1, "dataset": dataset, "representation": representation,
            "runs_per_split": args.runs, "std_ddof": 0, "yield_units": "fraction",
            "config": config, "output_dir": str(output), "jobs": jobs}
    if not args.splits:
        plan["runs_per_ratio"] = args.runs
    return plan


def random_jobs(args, preparation, data_root, dataset, representation, output, start_seed):
    ratios = args.ratios or preparation["data"]["random_split_ratios"]
    if ratios and isinstance(ratios[0], (int, float)):
        ratios = [ratios]
    ratios = [list(ratio) for ratio in ratios]
    groups = [split_ratio_name({"data": {"split_method": "random", "random_split_ratios": ratio}})
              for ratio in ratios]
    if not groups or len(groups) != len(set(groups)):
        raise ValueError("Provide distinct split ratios")
    # Resolve all inputs before launching the first training job. Directory
    # numbering is not a seed contract: select by the manifest's actual seed.
    jobs = []
    source = None
    for ratio, group in zip(ratios, groups):
        candidates = {}
        for directory in sorted((data_root / dataset / group).glob("Random*")):
            if not (directory / "split.json").is_file():
                continue
            manifest = read_split_manifest(directory)
            definition = manifest["definition"]
            if (definition.get("dataset") != dataset or definition.get("split_method") != "random"
                    or definition.get("random_split_ratios", definition.get("split_ratios")) != ratio):
                raise ValueError(f"Split metadata does not match {dataset}/{group}: {directory}")
            seed = definition["seed"]
            if seed in candidates:
                previous = candidates[seed][1]["definition"]
                if ("random_split_ratios" in previous) != ("random_split_ratios" in definition):
                    if "random_split_ratios" in previous:
                        continue
                    candidates[seed] = (directory, manifest)
                    continue
                raise ValueError(f"Ambiguous prepared splits for {group}, seed={seed}")
            candidates[seed] = (directory, manifest)
        for repeat, seed in enumerate(range(start_seed, start_seed + args.runs), 1):
            if seed not in candidates:
                raise FileNotFoundError(f"Missing {dataset}/{group}, seed={seed}. {PREPARE_HINT}")
            directory, manifest = candidates[seed]
            if manifest.get("prepared", {}).get("version") != 1:
                raise ValueError(f"Missing preparation metadata: {directory}. {PREPARE_HINT}")
            for stage in ("train", "val", "test"):
                for path in (directory / f"{stage}.csv", directory / representation / f"{stage}.pt"):
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing {path}. {PREPARE_HINT}")
            fingerprint = manifest["frame_fingerprint"]
            if source is not None and source != fingerprint:
                raise ValueError("All splits must use the same source data fingerprint")
            source = fingerprint
            jobs.append({"ratio": group.removeprefix("Random_split_"), "split_ratios": ratio,
                         "repeat": repeat, "seed": seed, "split_id": directory.name,
                         "split_identity": manifest["identity"], "frame_fingerprint": fingerprint,
                         "data_dir": str(directory.resolve()),
                         "run_dir": str(output / group / f"repeat_{repeat}_seed_{seed}")})

    return jobs


def paths_for(job):
    root = Path(job["run_dir"])
    weights = root / "checkpoints"
    return {"input": root / "input.yaml", "saved": weights / "config-ndp.yaml",
            "best": weights / "best-ndp.ckpt", "last": weights / "last-ndp.ckpt",
            "training": root / "training", "evaluation": root / "evaluation",
            "state": root / "state.json"}


def commands_for(job, args):
    paths = paths_for(job)
    device = ["--cpu"] if args.cpu else (["--gpu", args.gpu] if args.gpu is not None else [])
    train = [sys.executable, str(ROOT / "train.py"), "--config", str(paths["input"]),
             "--data-dir", job["data_dir"], "--run-name", "ndp",
             "--checkpoint-dir", str(paths["best"].parent), "--output-dir", str(paths["training"]), *device]
    evaluate = [sys.executable, "-m", "src.general_yield_prediction", "--config", str(paths["saved"]),
                "--checkpoint", str(paths["best"]), "--split", "test",
                "--output-dir", str(paths["evaluation"]), *device]
    return train, evaluate


def write_run_config(plan, job):
    import yaml

    config = deepcopy(plan["config"])
    config["seed"] = job["seed"]
    config["data"]["data_dir"] = job["data_dir"]
    config["training"].update(seed=job["seed"], validation_seed=job["seed"])
    path = paths_for(job)["input"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def read_metrics(job, plan):
    paths = paths_for(job)
    path = paths["evaluation"] / "metrics.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    if len(records) != 1:
        raise ValueError(f"Expected one overall metric row: {path}")
    scores = {metric: float(records[0][metric]) for metric in METRICS}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"Nonfinite evaluation metrics: {path}")
    metadata = json.loads((paths["evaluation"] / "evaluation_metadata.json").read_text(encoding="utf-8"))
    evaluated_config = metadata.get("config", {})
    if (metadata.get("task") != "general_yield_prediction" or metadata.get("split") != "test"
            or evaluated_config.get("seed") != job["seed"] or metadata.get("yield_units") != "fraction"
            or evaluated_config.get("data", {}).get("data_dir") != job["data_dir"]
            or evaluated_config.get("data", {}).get("representation") != plan["representation"]
            or Path(metadata.get("checkpoint", "")).resolve() != paths["best"].resolve()):
        raise ValueError(f"Evaluation metadata does not match this run: {path.parent}")
    group_key = "split" if "split" in job else "ratio"
    return {"dataset": plan["dataset"], "representation": plan["representation"],
            group_key: job[group_key], "repeat": job["repeat"], "seed": job["seed"],
            "split_id": job["split_id"], "data_dir": job["data_dir"],
            "yield_units": "fraction", **scores, "evaluation_dir": str(path.parent)}


def summarize(rows, expected_runs):
    """Equal weight per independently trained model; population std (ddof=0)."""
    groups = {}
    for row in rows:
        group_key = "split" if "split" in row else "ratio"
        groups.setdefault((row["dataset"], row["representation"], group_key, row[group_key]), []).append(row)
    result = []
    for (dataset, representation, group_key, name), group in groups.items():
        if len({row["seed"] for row in group}) != len(group) or len(group) > expected_runs:
            raise ValueError(f"Duplicate or too many runs for {group_key} {name}")
        summary = {"dataset": dataset, "representation": representation, group_key: name,
                   "n_runs": len(group), "expected_runs": expected_runs,
                   "complete": len(group) == expected_runs, "std_ddof": 0, "yield_units": "fraction"}
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            summary[f"{metric}_mean"] = statistics.mean(values)
            summary[f"{metric}_std"] = statistics.pstdev(values)
        result.append(summary)
    return result


def write_tables(plan, rows):
    summaries = summarize(rows, plan["runs_per_split"])
    for filename, records in (("metrics.csv", rows), ("summary.csv", summaries)):
        if records:
            path = Path(plan["output_dir"]) / filename
            temporary = path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            temporary.replace(path)
    return summaries


def job_label(job):
    group_key = "split" if "split" in job else "ratio"
    return f"{group_key}={job[group_key]}"


def execute_plan(plan, args):
    output = Path(plan["output_dir"])
    if args.dry_run:
        for job in plan["jobs"]:
            print(f"\n{job_label(job)} repeat={job['repeat']} seed={job['seed']} data={job['data_dir']}")
            for command in commands_for(job, args):
                print(shlex.join(command))
        print(f"\n{len(plan['jobs'])} training/evaluation pairs; summary: {output / 'summary.csv'}")
        return output
    output.mkdir(parents=True, exist_ok=True)
    # Keep the lock file in place: unlinking it would let another process lock
    # a different inode while this output directory is still in use.
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"An experiment is already running in {output}; "
                               "use a different --output-dir or wait for it to finish") from None
        return _execute_plan(plan, args)


def _execute_plan(plan, args):
    output = Path(plan["output_dir"])
    experiment = output / "experiment.json"
    if not args.aggregate_only:
        # Remove generated runs for old ratios/names/seeds while retaining
        # unrelated files and the output lock.
        for group in ("Random_split_*", *NAMED_SPLITS):
            for directory in output.glob(f"{group}/repeat_*_seed_*"):
                if directory.is_symlink():
                    directory.unlink()
                elif directory.is_dir():
                    shutil.rmtree(directory)
        for filename in ("metrics.csv", "summary.csv", "metrics.csv.tmp", "summary.csv.tmp"):
            (output / filename).unlink(missing_ok=True)
        write_json(experiment, plan)

    rows = []
    for index, job in enumerate(plan["jobs"], 1):
        paths = paths_for(job)
        print(f"\n[{index}/{len(plan['jobs'])}] {job_label(job)} repeat={job['repeat']} seed={job['seed']}", flush=True)
        if args.aggregate_only:
            state = json.loads(paths["state"].read_text(encoding="utf-8")) if paths["state"].exists() else {}
            if state.get("stage") != "complete":
                raise FileNotFoundError(f"Run is incomplete: {job['run_dir']}; rerun training to regenerate it")
            row = read_metrics(job, plan)
        else:
            write_run_config(plan, job)
            train, evaluate = commands_for(job, args)
            print(shlex.join(train), flush=True)
            subprocess.run(train, cwd=ROOT, check=True)
            if not paths["best"].is_file() or not paths["saved"].is_file():
                raise FileNotFoundError(f"Training did not produce best weights and config: {job['run_dir']}")
            write_json(paths["state"], {"stage": "trained"})
            print(shlex.join(evaluate), flush=True)
            subprocess.run(evaluate, cwd=ROOT, check=True)
            row = read_metrics(job, plan)
            write_json(paths["state"], {"stage": "complete"})
        rows.append(row)
        if not args.aggregate_only:
            write_tables(plan, rows)
    summaries = write_tables(plan, rows)
    for row in summaries:
        values = "  ".join(f"{metric.upper()}={row[f'{metric}_mean']:.6f} ± {row[f'{metric}_std']:.6f}"
                           for metric in METRICS)
        print(f"{row.get('split', row.get('ratio'))} (n={row['n_runs']}): {values}")
    print(f"Per-run metrics: {output / 'metrics.csv'}\nMean/std: {output / 'summary.csv'}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/yield_predict.yaml", help="Training template")
    parser.add_argument("--data-config", default="configs/data.yaml", help="Default ratio list and first split seed")
    parser.add_argument("--dataset", help="Default: dataset selected by the training template")
    parser.add_argument("--data-root", help="Prepared data root containing dataset directories")
    parser.add_argument("--representation", choices=REPRESENTATIONS)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ratios", nargs="+", type=parse_ratio,
                           help="For example: 70:30 50:50 5:95; default: data config ratios")
    selection.add_argument("--splits", "--split-name", nargs="+", type=parse_named_split,
                           help=f"Named Ahneman splits: {', '.join(NAMED_SPLITS)}, or all")
    parser.add_argument("--exclude-splits", nargs="+", type=parse_named_split,
                        help="Omit specific named splits from --splits all")
    parser.add_argument("--runs", type=int,
                        help="Independent models per group (default: 1 for --splits, 5 for random ratios)")
    parser.add_argument("--start-seed", type=int,
                        help="First split/training seed; named splits keep their prepared rows fixed")
    parser.add_argument("--output-dir",
                        help="Default: outputs/ndp_random_splits/<dataset>/<representation>; --splits uses ndp_named_splits")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--evaluation-repeats", type=int, help="Diffusion sampling repeats within one evaluation; independent of --runs")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu")
    device.add_argument("--cpu", action="store_true")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--dry-run", action="store_true", help="Validate all prepared splits and print commands without running/writing")
    operation.add_argument("--resume", action="store_true", help="Compatibility flag; also overwrite results and restart all runs")
    operation.add_argument("--aggregate-only", action="store_true", help="Recalculate tables from a fully completed experiment")
    args = parser.parse_args(argv)
    if args.exclude_splits:
        if args.splits != ["all"] or "all" in args.exclude_splits:
            parser.error("--exclude-splits requires --splits all and individual split names")
        args.splits = [name for name in NAMED_SPLITS if name not in args.exclude_splits]
        if not args.splits:
            parser.error("At least one named split must remain")
    for key in ("runs", "max_epochs", "num_samples", "sampling_steps", "evaluation_repeats"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.runs is None:
        args.runs = 1 if args.splits else 5
    # This orchestration process never imports torch. Each child configures CUDA
    # visibility in its own CLI bootstrap before loading the model.
    return execute_plan(build_plan(args), args)


if __name__ == "__main__":
    main()
