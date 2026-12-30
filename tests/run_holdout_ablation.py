"""Hold out 10% of training tasks for validation on 10 named OOD splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scripts.run_yield_prediction import NAMED_SPLITS, build_plan, write_json
from src.data.splits import OOD_TASK_HOLDOUT

SPLITS = [s for s in NAMED_SPLITS if s not in {"Halide_Cl", "Nonpyridyl", "Plate2"}]
SEED = 2026
CHANGES = {
    "baseline": {},
    "lr3": {"training.lr": 0.0003},
    "lr_half": {"training.lr": 0.00005},
    "linear": {"model.yield_head": "linear"},
    "small": {"model.hidden_dim": 128},
    "shallow": {"model.layers": 2},
    "attention": {"model.target_attention": True},
    "auxiliary": {"model.auxiliary_context": True},
    "dropout": {"model.dropout": 0.05},
    "ema90": {"training.ema_decay": 0.9},
    "decay": {"training.weight_decay": 0.01},
    "v": {"diffusion.prediction_type": "v"},
    "batch1": {"training.task_batch_size": 1},
    "batch2": {"training.task_batch_size": 2},
    "cosine": {"diffusion.schedule": "cosine"},
    "steps5": {"evaluation.sampling_steps": 5},
}


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configured(base, changes):
    c = deepcopy(base)
    for key, value in changes.items():
        section, field = key.split(".")
        c[section][field] = value
    return c


def start_worker(devices):
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.get() if devices is not None else ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    if devices is not None and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")


def fit(job, c, directory):
    import torch
    from src.workflow import (configuration, prepare, build_model, move_task_to_device,
                              ValidationStopper, train_epoch, training_state, validation)
    from src.util.utils import seed_everything
    from src.data.splits import split_identity
    from run_named_splits_ablation import reaction_projection_cache

    c = deepcopy(c)
    c["data"]["data_dir"] = job["data_dir"]
    directory.mkdir(exist_ok=True, parents=True)
    spec = directory/"input.yaml"
    if (directory/"result.json").exists():
        if yaml.safe_load(spec.read_text()) != c:
            raise ValueError(f"{directory} input changed")
        return read(directory/"result.json")
    spec.write_text(yaml.safe_dump(c, sort_keys=False))
    c = configuration(spec, for_training=True)
    seed_everything(SEED)
    torch.set_float32_matmul_precision("high")
    data = prepare(c)
    summary = data.summary()
    counts = summary["split_task_counts"]
    if (split_identity(c) != job["split_identity"]
            or summary["validation_source"] != OOD_TASK_HOLDOUT
            or counts["val"] != (counts["train"] + counts["val"] + 9) // 10
            or summary["train_validation_overlap_tasks"]
            or any(summary[k] for k in ("train_validation_overlap_rows", "train_test_overlap_rows",
                                        "validation_test_overlap_rows"))):
        raise ValueError("Unexpected validation membership")
    write_json(directory/"membership.json", data.split_assignment.row_indices)
    t = c["training"]
    model = build_model(c, data).to("cuda" if torch.cuda.is_available() else "cpu")
    train, optimizer, ema, decay = training_state(model, data, t)
    val = [move_task_to_device(task, model.device) for task in data.tasks["val"]]
    stopper = ValidationStopper(t["patience"])
    best = None
    curve = []
    started = time.monotonic()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for epoch in range(1, t["max_epochs"] + 1):
        loss, _ = train_epoch(model, train, optimizer, ema, random_split=False,
                              task_batch_size=t["task_batch_size"], ema_decay=decay,
                              gradient_clip_val=t["gradient_clip_val"])
        if epoch % t["check_val_every_n_epoch"] == 0 or epoch == t["max_epochs"]:
            with reaction_projection_cache(ema):
                score = validation(ema, val, c)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation R2")
            improved, stop = stopper.observe(score)
            curve.append(dict(epoch=epoch, loss=loss, val_r2=score))
            if improved:
                best = deepcopy(ema.state_dict())
                best_epoch = epoch
            if epoch % 50 == 0 or len(curve) == 1 or stop:
                write_json(directory/"status.json", dict(gpu=gpu, epoch=epoch, best=stopper.best,
                                                         seconds=time.monotonic()-started))
            if stop:
                break
    ema.load_state_dict(best)
    best_score = stopper.best
    c["evaluation"]["checkpoint"] = str(directory/"best.ckpt")
    c["evaluation"]["matmul_precision"] = "highest"
    (directory/"config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    ema.save_checkpoint(directory/"best.ckpt", config=c, split_identity=split_identity(c),
                        epoch=best_epoch, best_validation_r2=best_score,
                        validation_source=summary["validation_source"])
    result = dict(split=job["split"], epoch=best_epoch, val_r2=best_score, gpu=gpu,
                  completed=epoch, seconds=time.monotonic()-started, **summary["split_row_counts"])
    table(directory/"curve.csv", curve)
    write_json(directory/"result.json", result)
    return result


def evaluate(directory):
    import torch
    from src.workflow import load_run, evaluate_yields
    from src.metrics.regression import point_regression_metrics
    from run_named_splits_ablation import reaction_projection_cache
    cfg, data, model = load_run(directory/"config.yaml", device="cuda" if torch.cuda.is_available() else "cpu", prediction_only=True)
    if data.split_assignment.row_indices != read(directory/"membership.json"):
        raise ValueError("Evaluation split changed")
    with reaction_projection_cache(model):
        rows = evaluate_yields(model, data.tasks["test"], cfg)
    if rows.row_id.duplicated().any() or len(rows) != data.split_row_counts["test"]:
        raise ValueError("Evaluation row mismatch")
    rows.to_csv(directory/"predictions.csv", index=False)
    return point_regression_metrics(rows.true_yield, rows.prediction_mean)


def stage(pool, out, label, profiles, jobs):
    path = out/label
    pending = {}
    for key, config in profiles.items():
        for job in jobs:
            pending[pool.submit(fit, job, config, path/key/job["split"])] = key
    rows = []
    for f in as_completed(pending):
        row = dict(profile=pending[f], **f.result())
        rows.append(row)
        print(label, len(rows), len(pending), row["profile"], row["split"], round(row["val_r2"],5), flush=True)
    rows.sort(key=lambda r:(r["profile"], r["split"]))
    table(path/"scores.csv", rows)
    stats = []
    for key in profiles:
        scores = [r["val_r2"] for r in rows if r["profile"] == key]
        stats.append(dict(profile=key, val_r2=statistics.mean(scores), splits=len(scores)))
    stats.sort(key=lambda r:-r["val_r2"])
    table(path/"ranking.csv", stats)
    return [r["profile"] for r in stats]


def score_frozen(pool, out, label, profiles, jobs):
    """Score only after model selection. No test score affects promotion or ranking."""
    frozen = read(out/"frozen.json")
    pending = {pool.submit(evaluate, out/label/k/j["split"]): (k, j["split"])
               for k in profiles for j in jobs}
    results = []
    for f in as_completed(pending):
        key, name = pending[f]
        results.append(dict(profile=key, split=name, **f.result()))
    results.sort(key=lambda r: (r["profile"], r["split"]))
    dest = out if label == "final" else out/label
    table(dest/"test.csv", results)
    with (out/label/"ranking.csv").open() as handle:
        ranking = list(csv.DictReader(handle))
    if label == "final" and ranking[0]["profile"] != frozen["winner"]:
        raise ValueError("Frozen winner differs from validation ranking")
    summary = []
    baseline = statistics.mean(r["r2"] for r in results if r["profile"] == "baseline")
    for row in ranking:
        name = row["profile"]
        rows = [r for r in results if r["profile"] == name]
        r2 = statistics.mean(r["r2"] for r in rows)
        summary.append(dict(profile=name, val_r2=row["val_r2"], r2=r2, delta_r2=r2-baseline,
                            mae_pct_points=100*statistics.mean(r["mae"] for r in rows),
                            rmse_pct_points=100*statistics.mean(r["rmse"] for r in rows)))
    table(dest/"summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", default=list(map(str,range(8))))
    parser.add_argument("--config",default="configs/yield_predict.yaml")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs/ablation/ahneman_task_holdout10_2026")
    parser.add_argument("--screen-epochs",type=int,default=200)
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--evaluate-screen", action="store_true",
                        help="Also evaluate all short runs after freezing the full-run winner")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    options = argparse.Namespace(config=args.config,data_config="configs/data.yaml",dataset=None,data_root=None,
        representation="role_aware_morgan",splits=SPLITS,start_seed=SEED,runs=1,output_dir=str(out),
        max_epochs=None,num_samples=None,sampling_steps=None,evaluation_repeats=None)
    plan = build_plan(options)
    jobs = plan["jobs"]
    base = plan["config"]
    base["seed"] = SEED
    base["training"].update(seed=SEED,validation_seed=SEED,enable_progress_bar=False)
    plan.update(screen_epochs=args.screen_epochs,changes=CHANGES,
                validation_source=OOD_TASK_HOLDOUT,device="cpu" if args.cpu_workers else "cuda")
    if (out/"plan.json").exists() and read(out/"plan.json") != plan:
        raise ValueError("Use a new output directory for changed inputs")
    write_json(out/"plan.json",plan)
    ctx = mp.get_context("fork" if args.cpu_workers else "spawn")
    if args.cpu_workers:
        start_worker(None)
        from src.workflow import train_epoch  # load modules once before CPU workers fork
        devices = None
    else:
        devices = ctx.Queue()
        for gpu in args.gpus:
            devices.put(gpu)
    with ProcessPoolExecutor(args.cpu_workers or len(args.gpus),mp_context=ctx,
                             initializer=start_worker,initargs=(devices,)) as pool:
        screen = {k:configured(base,{**v,"training.max_epochs":args.screen_epochs}) for k,v in CHANGES.items()}
        ranking = stage(pool,out,"screen",screen,jobs)
        # Promote five single-factor changes plus baseline. Combine positive changes
        # on distinct axes, in descending inner validation order.
        promote = ["baseline"] + [k for k in ranking if k != "baseline"][:5]
        final = {k:configured(base,CHANGES[k]) for k in promote}
        combo = {}
        for key in ranking[:ranking.index("baseline")]:
            for field,value in CHANGES[key].items():
                combo.setdefault(field,value)
            if len(combo) >= 3:
                break
        if len(combo)>1:
            final["combined"] = configured(base,combo)
        write_json(out/"promoted.json",final)
        order = stage(pool,out,"final",final,jobs)
        winner = order[0]
        write_json(out/"frozen.json",dict(winner=winner,ranking=order,config=final[winner]))
        (out/"best_config.yaml").write_text(yaml.safe_dump(final[winner],sort_keys=False))
        score_frozen(pool, out, "final", final, jobs)
        if args.evaluate_screen:
            score_frozen(pool, out, "screen", screen, jobs)
        print("Frozen winner:",winner,flush=True)


if __name__ == "__main__":
    main()
