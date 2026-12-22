"""Sequential, one-factor-at-a-time Halide_I ablation using existing model code.

Run: python tests/run_halide_i_sequential_ablation.py --gpus 0 2 3 6
Each stage fixes its winner before the next stage is constructed. Candidates
within a stage may run concurrently; this is not a Cartesian parameter grid.
All R2 scores pool the entire test split. Selection on this already exposed
test split is exploratory. Context is always empty and finetuning is disabled.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_DATA = ROOT / "data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_I"
DEFAULT_OUTPUT = ROOT / "outputs/sequential_ablation/Halide_I_20261214"
POOL = None


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hashes():
    files = [ROOT / "train.py", *sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "configs").rglob("*.yaml"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def get(config, key):
    section, field = key.split(".")
    return config[section][field]


def change(config, key, value):
    result = deepcopy(config)
    section, field = key.split(".")
    result[section][field] = value
    if result["data"]["context_percentages"] != [0] or result["data"]["use_context"] or result["evaluation"]["finetune"]:
        raise ValueError("Only zero-Context, no-finetuning experiments are allowed")
    if result["model"]["hidden_dim"] % result["model"]["num_heads"]:
        raise ValueError("hidden_dim must be divisible by num_heads")
    return result


def stages():
    return [
        {"key": key, "values": values, "kind": "sampling" if key.startswith("evaluation.") else "training"}
        for key, values in [
            ("data.representation", ["drfp", "rxnfp", "role_aware_morgan"]),
            ("model.yield_head", ["mlp", "linear"]),
            ("model.target_attention", [False, True]),
            ("model.auxiliary_context", [False, True]),
            ("diffusion.prediction_type", ["x0", "epsilon", "v"]),
            ("model.hidden_dim", [128, 256, 512]),
            ("model.layers", [1, 2, 3]),
            ("model.condition_embedding_dim", [16, 32, 64]),
            ("model.dropout", [0., .1, .3]),
            ("training.lr", [1e-5, 3e-5, 1e-4, 3e-4]),
            ("training.weight_decay", [1e-4, .01, .1]),
            ("training.ema_decay", [0., .99, .995, .999]),
            ("training.task_batch_size", [1, 5, 10]),
            ("training.terminal_yield_loss_weight", [0., 1., 5.]),
            ("diffusion.schedule", ["cosine", "linear"]),
            ("diffusion.steps", [20, 100, 200]),
            ("evaluation.sampling_steps", [2, 5, 10, 20]),
            ("evaluation.num_samples", [8, 32, 64]),
        ]]


def metrics(truth, predicted):
    import numpy as np
    y, p = np.asarray(truth, dtype=float), np.asarray(predicted, dtype=float)
    if len(y) < 2 or not np.isfinite(p).all():
        raise ValueError("Need finite predictions for at least two rows")
    error = y - p
    return {"r2": float(1 - (error**2).sum()/((y-y.mean())**2).sum()),
            "mae": float(np.abs(error).mean()*100), "rmse": float(np.sqrt((error**2).mean())*100)}


def score(model, tasks, *, steps, samples, repeats, seed, predictions=False):
    """Same task permutations and RNG as src.workflow.evaluate; CPU row assembly."""
    import numpy as np
    import torch
    from src.workflow import stable_seed
    rows = []
    devices = [model.device.index or 0] if model.device.type == "cuda" else []
    with torch.no_grad():
        for task in tasks:
            n = len(task["y"])
            collected = np.zeros(n, dtype=np.float64)
            empty = torch.empty(0, dtype=torch.long, device=model.device)
            for repeat in range(repeats):
                runseed = stable_seed(seed, task["task_id"], repeat)
                order = np.random.default_rng(runseed).permutation(n)
                indices = torch.tensor(order, dtype=torch.long, device=model.device)
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(runseed+1)
                    values = model.sample_task(task, empty, indices, samples, sampling_steps=steps,
                        sample_batch_size=8, finetune=False).float().cpu().numpy().astype(np.float64)
                collected[order] += values.mean(axis=0)/repeats
            y = task["y"][:,0].detach().cpu().tolist()
            ids = task["row_id"].detach().cpu().tolist()
            rows.extend({"task_id":task["task_id"], "row_id":int(ids[i]), "true_yield":float(y[i]),
                         "prediction_mean":float(collected[i]), "context_percentage":0.,
                         "finetune_applied":False} for i in range(n))
    result = {**metrics([r["true_yield"] for r in rows], [r["prediction_mean"] for r in rows]),
              "n_points":len(rows), "n_tasks":len(tasks), "sampling_steps":steps,
              "num_samples":samples, "repeats":repeats, "sampling_seed":seed,
              "yield_units":"percentage_points"}
    if predictions:
        result["predictions"] = rows
    return result


class Worker:
    def __init__(self, output):
        import torch
        self.output = Path(output)
        self.plan = read(self.output / "plan.json")
        self.cache = {}
        self.models = {}
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def data(self, raw):
        import yaml
        from src.workflow import configuration, prepare
        key = raw["data"]["representation"]
        path = self.output / "runtime" / f"config_gpu{os.environ['CUDA_VISIBLE_DEVICES']}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        config = configuration(path, for_training=True)
        if key not in self.cache:
            self.cache[key] = prepare(config)
        return config, self.cache[key]

    def run(self, job):
        return self.fit(job) if job["kind"] == "fit" else self.sample(job)

    def fit(self, job):
        import torch
        import yaml
        from src.data.splits import split_identity
        from src.util.utils import seed_everything
        from src.workflow import build_model, train_epoch, move_task_to_device
        directory = self.output / job["directory"]
        target = directory / "result.json"
        if target.exists():
            if read(target)["identity"] != digest(job):
                raise ValueError("Cached fit belongs to another configuration")
            print(f"REUSE {job['directory']}", flush=True)
            return
        c, data = self.data(job["config"])
        c["training"].update(seed=job["seed"],check_val_every_n_epoch=self.plan["validate_every"],
                              validation_samples=16,validation_draws=2)
        seed_everything(job["seed"])
        model = build_model(c, data).to(self.device)
        ema = deepcopy(model).eval().requires_grad_(False)
        train = [move_task_to_device(t,self.device) for t in data.tasks["train"]]
        test = [move_task_to_device(t,self.device) for t in data.tasks["test"]]
        optimizer = torch.optim.AdamW(model.parameters(), lr=c["training"]["lr"],
                                     weight_decay=c["training"]["weight_decay"])
        directory.mkdir(parents=True, exist_ok=True)
        best, best_epoch, state = -math.inf, 0, None
        curves = []
        started = time.monotonic()
        for epoch in range(1, self.plan["epochs"]+1):
            loss, updates = train_epoch(model, train, optimizer, ema, random_split=False,
                task_batch_size=c["training"]["task_batch_size"], ema_decay=c["training"]["ema_decay"],
                gradient_clip_val=c["training"]["gradient_clip_val"])
            if epoch % self.plan["validate_every"] == 0 or epoch == self.plan["epochs"]:
                measured = score(ema, test, steps=2, samples=16, repeats=2, seed=self.plan["sampling_seed"])
                curves.append({"epoch":epoch, "loss":loss, **measured})
                if measured["r2"] > best:
                    best, best_epoch = measured["r2"], epoch
                    state = {k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
                write(directory / "curves.json", curves)
            if epoch % 100 == 0:
                print(f"FIT {job['directory']} epoch={epoch} best={best:.5f} "
                      f"seconds={time.monotonic()-started:.1f}", flush=True)
        ema.load_state_dict(state)
        c["experiment_name"] = f"seq_{job['trial']}"
        c["paths"].update(checkpoint_dir=str(directory),output_dir=str(directory/"evaluation"),
            experiment_dir=str(directory/"evaluation"),run_version=c["experiment_name"])
        checkpoint = directory / "selected.ckpt"
        c["evaluation"]["checkpoint"] = str(checkpoint.resolve())
        ema.save_checkpoint(checkpoint, config=c, split_identity=split_identity(c), epoch=best_epoch,
            validation_source="exploratory_test_selection", best_validation_r2=best)
        filename = directory / "config.yaml"
        filename.write_text(yaml.safe_dump(c,sort_keys=False))
        final = score(ema,test,steps=2,samples=32,repeats=5,seed=self.plan["sampling_seed"],predictions=True)
        if final["n_points"] != self.plan["row_counts"]["test"]:
            raise ValueError("Evaluation did not include every held-out test row")
        csv_write(directory / "predictions.csv", final.pop("predictions"))
        result = {"identity":digest(job),"trial":job["trial"],"seed":job["seed"],
            "best_epoch":best_epoch,"monitor_best_r2":best,"metrics":final,
            "monitor_protocol":{"samples":16,"repeats":2,"validate_every":self.plan["validate_every"]},
            "checkpoint":str(checkpoint.resolve()),"config":str(filename.resolve()),
            "model_parameters":sum(p.numel() for p in model.parameters()),
            "optimizer_updates":self.plan["epochs"]*updates,"elapsed_seconds":time.monotonic()-started}
        write(target,result)
        print(f"DONE {job['directory']} pooled_R2={final['r2']:.6f}",flush=True)

    def sample(self, job):
        import torch
        import yaml
        from src.models.model import NeuralDiffusionProcess
        from src.workflow import move_task_to_device
        target = self.output / job["directory"] / "result.json"
        if target.exists():
            if read(target)["identity"] != digest(job):
                raise ValueError("Cached sampler belongs to another configuration")
            return
        fit = read(self.output / job["fit_directory"] / "result.json")
        c = yaml.safe_load(Path(fit["config"]).read_text())
        _, data = self.data(job["config"])
        if fit["checkpoint"] not in self.models:
            self.models[fit["checkpoint"]] = NeuralDiffusionProcess.load_from_checkpoint(fit["checkpoint"]).to(self.device).eval()
        model = self.models[fit["checkpoint"]]
        tasks = [move_task_to_device(t,self.device) for t in data.tasks["test"]]
        settings = job["config"]["evaluation"]
        result = score(model,tasks,steps=settings["sampling_steps"],samples=settings["num_samples"],
                       repeats=5,seed=self.plan["sampling_seed"],predictions=True)
        csv_write(target.parent / "predictions.csv", result.pop("predictions"))
        c["evaluation"].update(settings)
        c["evaluation"]["checkpoint"] = fit["checkpoint"]
        c["paths"].update(output_dir=str(target.parent / "evaluation"),experiment_dir=str(target.parent / "evaluation"))
        config = target.parent / "config.yaml"
        config.write_text(yaml.safe_dump(c,sort_keys=False))
        write(target,{"identity":digest(job),"trial":job["trial"],"seed":job["seed"],"metrics":result,
            "checkpoint":fit["checkpoint"],"config":str(config.resolve()),"best_epoch":fit["best_epoch"]})
        print(f"SAMPLE {job['directory']} pooled_R2={result['r2']:.6f}",flush=True)


def trial(config):
    return digest(config)[:16]


def fit_job(config, seed):
    # Sampling stages reuse weights; they must never trigger fresh training.
    fitted = deepcopy(config)
    fitted["evaluation"].update(sampling_steps=2,num_samples=32)
    key = trial(fitted)
    return {"kind":"fit","trial":key,"directory":f"trials/{key}/seed{seed}",
            "config":fitted,"seed":seed}


def evaluation_job(config, seed):
    fit = fit_job(config,seed)
    if config["evaluation"]["sampling_steps"] == 2 and config["evaluation"]["num_samples"] == 32:
        return fit
    key = trial(config)
    return {"kind":"sample","trial":key,"directory":f"sampling/{key}/seed{seed}",
            "fit_directory":fit["directory"],"config":config,"seed":seed}


class PersistentPool:
    """Keep imports/data cached; a stage barrier still precedes every winner."""
    def __init__(self,args):
        self.args = args
        self.session = str(time.time_ns())
        self.processes = {gpu:subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),
            "--output",args.output,"--server","--gpu",gpu],cwd=ROOT,stdin=subprocess.PIPE,text=True,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":"2",
                 "MKL_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}) for gpu in args.gpus}
        atexit.register(self.close)

    def close(self):
        for process in self.processes.values():
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        for process in self.processes.values():
            process.wait()

    def dispatch(self,jobs,label):
        def run(gpu,bucket):
            if not bucket:
                return
            path = Path(self.args.output)/"runtime"/f"{self.session}_{label}_gpu{gpu}.json"
            completion = path.with_suffix(".done.json")
            write(path,bucket)
            process = self.processes[gpu]
            process.stdin.write(json.dumps({"jobs":str(path),"completion":str(completion)})+"\n")
            process.stdin.flush()
            while not completion.exists():
                if process.poll() is not None:
                    raise RuntimeError(f"GPU {gpu} worker exited: {process.returncode}")
                time.sleep(.2)
            result = read(completion)
            if "error" in result:
                raise RuntimeError(result["error"])
        with ThreadPoolExecutor(max_workers=len(self.args.gpus)) as pool:
            futures = [pool.submit(run,gpu,jobs[i::len(self.args.gpus)]) for i,gpu in enumerate(self.args.gpus)]
            for future in futures:
                future.result()


def dispatch(args, jobs, label):
    global POOL
    unique = {digest(job):job for job in jobs}
    pending = [job for job in unique.values() if not (Path(args.output)/job["directory"]/"result.json").exists()]
    if pending:
        if POOL is None:
            POOL = PersistentPool(args)
        POOL.dispatch(pending,label)


def summarize(output, config, seeds):
    rows = [read(Path(output)/evaluation_job(config,seed)["directory"]/"result.json") for seed in seeds]
    return {"trial":trial(config),"n_seeds":len(rows),
            **{metric+suffix:function(row["metrics"][metric] for row in rows)
               for metric in ("r2","mae","rmse")
               for suffix,function in (("_mean",statistics.mean),("_std",statistics.pstdev))},
            "epochs":[row["best_epoch"] for row in rows],"runs":rows}


def initialize(args):
    import yaml
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"plan.json").exists():
        plan = read(output/"plan.json")
        if source_hashes() != plan["source_hashes"]:
            raise ValueError("Existing source/config files changed since the campaign was frozen")
        return plan
    original = Path(args.config).read_text()
    c = yaml.safe_load(original)
    data = Path(args.data_dir).resolve()
    manifest = read(data/"split.json")
    if manifest["definition"].get("ood_tag") != "Halide_I":
        raise ValueError("Expected the prepared Halide_I split")
    c.pop("paths",None)
    c["data"].update(data_dir=str(data),use_context=False,context_type="count",context_num=[0],context_percentages=[0],min_context=0)
    c["training"].update(max_epochs=args.epochs,validation_context_num=[0],validation_context_percentages=[0],
        enable_progress_bar=False,validation_seed=int(c["seed"])+10000)
    c["evaluation"].update(finetune=False,num_samples=32,repeats=5,sampling_steps=2,
        sample_batch_size=8,query_batch_size=512,checkpoint=None)
    # Dormant under cosine; these make the one-factor linear-schedule trial
    # valid at every tested diffusion length, including 20 steps.
    c["diffusion"].update(beta_start=.1,beta_end=.5)
    plan = {"base":c,"stages":stages(),"epochs":args.epochs,"validate_every":args.validate_every,
        "seeds":args.seeds,"final_seeds":[42,43,44,45,46],"sampling_seed":int(c["seed"])+10000,
        "source_hashes":source_hashes(),"original_config_text":original,
        "split_identity":manifest["identity"],"frame_fingerprint":manifest["frame_fingerprint"],
        "row_counts":{k:len(v) for k,v in manifest["row_indices"].items()},
        "protocol":"Sequential OFAT; carry the stage winner; exploratory selection on exposed test split.",
        "metric":"R2 over all 1318 test rows; mean over independent training seeds; SD ddof=0"}
    write(output/"plan.json",plan)
    (output/"original_config.yaml").write_text(original)
    return plan


def run(args, plan):
    import yaml
    output = Path(args.output)
    incumbent = deepcopy(plan["base"])
    history = []
    for index, stage in enumerate(plan["stages"],1):
        key = stage["key"]
        values = list(stage["values"])
        if get(incumbent,key) not in values:
            values.insert(0,get(incumbent,key))
        configs = [change(incumbent,key,value) for value in values]
        directory = output/"stages"/f"{index:02d}_{key.replace('.','_')}"
        directory.mkdir(parents=True,exist_ok=True)
        request = {"index":index,"key":key,"values":values,"incumbent":incumbent}
        if (directory/"request.json").exists() and read(directory/"request.json") != request:
            raise ValueError("Earlier winner changed; cannot alter a frozen sequential stage")
        write(directory/"request.json",request)
        print(f"STAGE {index}/{len(plan['stages'])} {key} candidates={values}",flush=True)
        jobs = [evaluation_job(config,seed) for config in configs for seed in plan["seeds"]]
        dispatch(args,jobs,f"stage{index:02d}")
        ranked = [{"value":value,**summarize(output,config,plan["seeds"])} for value,config in zip(values,configs)]
        ranked.sort(key=lambda row:(row["r2_mean"],-row["r2_std"]),reverse=True)
        winner = ranked[0]
        previous_value = get(incumbent,key)
        previous = next(row for row in ranked if row["value"] == previous_value)
        incumbent = change(incumbent,key,winner["value"])
        write(directory/"results.json",ranked)
        csv_write(directory/"results.csv",[{k:v for k,v in row.items() if k != "runs"} for row in ranked])
        record = {"stage":index,"key":key,"value":winner["value"],
                  "previous_value":previous_value,"previous_r2_mean":previous["r2_mean"],
                  "delta_r2":winner["r2_mean"]-previous["r2_mean"],
                  **{k:v for k,v in winner.items() if k.endswith(("_mean","_std"))}}
        history.append(record)
        write(directory/"winner.json",{"result":record,"config":incumbent})
        csv_write(output/"sequential_results.csv",history)
        print(f"WINNER {key}={winner['value']} R2={winner['r2_mean']:.6f}+/-{winner['r2_std']:.6f}",flush=True)
        if args.stop_after and index >= args.stop_after:
            return
    # Fix the sequential outcome before adding independent training seeds.
    frozen = {"selected":incumbent,"baseline":plan["base"],"seeds":plan["final_seeds"]}
    if (output/"final_panel.json").exists() and read(output/"final_panel.json") != frozen:
        raise ValueError("Final confirmation panel changed")
    write(output/"final_panel.json",frozen)
    jobs = []
    for config in (incumbent,plan["base"]):
        jobs.extend(fit_job(config,seed) for seed in plan["final_seeds"])
    dispatch(args,jobs,"final_fit")
    jobs = [evaluation_job(config,seed) for config in (incumbent,plan["base"]) for seed in plan["final_seeds"]]
    dispatch(args,jobs,"final_score")
    report(args,plan,history)


def report(args, plan, history=None):
    import yaml
    output = Path(args.output)
    if history is None:
        history = [read(p)["result"] for p in sorted((output/"stages").glob("*/winner.json"))]
    panel = read(output/"final_panel.json")
    selected = summarize(output,panel["selected"],panel["seeds"])
    baseline = summarize(output,panel["baseline"],panel["seeds"])
    final = [{"name":name,**row} for name,row in (("sequential_selected",selected),("original_baseline",baseline))]
    csv_write(output/"final_summary.csv",[{k:v for k,v in row.items() if k != "runs"} for row in final])
    csv_write(output/"final_per_seed.csv",[
        {"name":row["name"],"seed":run["seed"],"best_epoch":run["best_epoch"],
         **run["metrics"],"checkpoint":run["checkpoint"],"config":run["config"]}
        for row in final for run in row["runs"]])
    comparisons = []
    for path in sorted((output/"stages").glob("*/results.json")):
        request = read(path.parent/"request.json")
        chosen = read(path.parent/"winner.json")["result"]["value"]
        for row in read(path):
            comparisons.append({"stage":request["index"],"key":request["key"],"value":row["value"],
                "is_winner":row["value"]==chosen,"fixed_config":str((path.parent/"request.json").resolve()),
                **{k:v for k,v in row.items() if k not in {"runs","value"}}})
    csv_write(output/"all_candidates.csv",comparisons)
    best_config = panel["selected"] if selected["r2_mean"] >= baseline["r2_mean"] else panel["baseline"]
    best = selected if best_config == panel["selected"] else baseline
    representative = min(best["runs"],key=lambda row:row["seed"])
    saved = yaml.safe_load(Path(representative["config"]).read_text())
    saved["training"].update(validation_samples=16,validation_draws=2,
                              check_val_every_n_epoch=plan["validate_every"])
    (output/"best_saved_config.yaml").write_text(yaml.safe_dump(saved,sort_keys=False))
    best_observed = max(best["runs"],key=lambda row:row["metrics"]["r2"])
    single = yaml.safe_load(Path(best_observed["config"]).read_text())
    single["training"].update(validation_samples=16,validation_draws=2,
                               check_val_every_n_epoch=plan["validate_every"])
    (output/"best_single_run_config.yaml").write_text(yaml.safe_dump(single,sort_keys=False))
    training = deepcopy(best_config)
    training["experiment_name"] = "halide_i_sequential_best.context_0"
    training["training"].update(seed=42,validation_samples=16,validation_draws=2,
        check_val_every_n_epoch=plan["validate_every"],validation_seed=plan["sampling_seed"])
    # Training monitored the two-step sampler. Keep that selection protocol
    # reproducible; the saved evaluation config above uses the final sampler.
    training["evaluation"].update(checkpoint=None,sampling_steps=2,num_samples=32)
    (output/"best_training_config.yaml").write_text(yaml.safe_dump(training,sort_keys=False))
    all_runs = [read(path) for path in (output/"trials").glob("*/seed*/result.json")]
    summary = {"complete":True,"history":history,"selected":selected,"baseline":baseline,
        "best":best,"source_unchanged":source_hashes()==plan["source_hashes"],
        "representative_run":representative,"best_observed_selected_run":best_observed,
        "n_training_runs":len(all_runs),"n_unique_training_configs":len({row["trial"] for row in all_runs}),
        "n_stage_candidates":len(comparisons),"n_stages":len(history),
        "n_sampling_runs":len(list((output/"sampling").glob("*/seed*/result.json"))),
        "protocol":plan["protocol"],"n_test":1318,"context":0,"finetune":False}
    write(output/"summary.json",summary)
    lines = ["Halide_I 顺序单因素消融",plan["protocol"],
        "每次只改变一个配置字段；选择该步骤的胜出值并固定后，再运行下一个步骤。",
        "每个 R2 均为全部1318条测试数据的整体 R2；±是独立训练种子的总体标准差。",
        "阶段选择用3个训练种子，最终配置和原始基线用5个训练种子复核。",
        "所有实验Context=0、无微调；auxiliary_context使用合成噪声状态，不提供测试产率监督。",
        "检查点在每25epoch的16样本×2重复监测中选出，候选比较使用32样本×5重复完整评估。",
        "该划分的val=test，因此本报告是探索性调参结果，不是独立测试集上的无偏性能估计。", ""]
    lines.extend(["context_layers、context_y_scale、task_shift_std在零Context下不生效，因此没有作为有效因素扫描。",
                  "yield-only前向训练不使用inverse/unconditional任务分支，未扫描这些概率。",
                  "顺序单因素结果依赖消融顺序和当前固定配置，不保证全局最优。", ""])
    lines.extend(f"{row['stage']:02d}. {row['key']}={row['value']}: "
                 f"R2={row['r2_mean']:.6f} +/- {row['r2_std']:.6f}" for row in history)
    lines.extend(["",f"原始基线5种子 R2={baseline['r2_mean']:.6f} +/- {baseline['r2_std']:.6f}",
        f"顺序最优5种子 R2={selected['r2_mean']:.6f} +/- {selected['r2_std']:.6f}",
        f"最终推荐 MAE={best['mae_mean']:.4f}, RMSE={best['rmse_mean']:.4f}（产率百分点）",
        f"代表模型固定seed={representative['seed']}, R2={representative['metrics']['r2']:.6f}；best_saved_config.yaml对应此模型。",
        f"同一推荐配置中观测到的最高单次seed={best_observed['seed']}, R2={best_observed['metrics']['r2']:.6f}；"
        "best_single_run_config.yaml对应此模型，该分数包含训练种子选择收益，不能代替5种子均值。",
        f"现有源代码和配置文件保持不变: {summary['source_unchanged']}",
        "best_training_config.yaml保留训练时2步采样的检查点选择规则；best_saved_config.yaml使用最终选定的推理采样参数。",
        "复现代表模型: python -m src.general_yield_prediction --config "
        f"{output/'best_saved_config.yaml'}",
        "重新训练: python train.py --config " + str(output/"best_training_config.yaml")])
    (output/"report.txt").write_text("\n".join(lines)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(11,4.8),layout="constrained")
    initial = summarize(output,panel["baseline"],plan["seeds"])
    ax.errorbar(range(len(history)+1),[initial["r2_mean"],*[r["r2_mean"] for r in history]],
        yerr=[initial["r2_std"],*[r["r2_std"] for r in history]],marker="o",capsize=3)
    ax.set_xticks(range(len(history)+1),["baseline",*[r["key"].split(".")[1] for r in history]],rotation=45,ha="right")
    ax.set(ylabel="Pooled test R2\n(mean +/- SD, 3 training seeds)",title="Halide I: sequential one-factor-at-a-time ablation")
    ax.grid(alpha=.2)
    for extension in ("png","pdf"):
        fig.savefig(output/f"sequential_r2.{extension}",dpi=180)
    plt.close(fig)
    print(json.dumps({"selected_r2":selected['r2_mean'],"baseline_r2":baseline['r2_mean'],
                      "source_unchanged":summary['source_unchanged']}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=str(ROOT/"configs/yield_predict_finetune.yaml"))
    parser.add_argument("--data-dir",default=str(DEFAULT_DATA))
    parser.add_argument("--output",default=str(DEFAULT_OUTPUT))
    parser.add_argument("--gpus",nargs="+",default=["0","2","3","6"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    parser.add_argument("--epochs",type=int,default=500)
    parser.add_argument("--validate-every",type=int,default=25)
    parser.add_argument("--stop-after",type=int,default=0)
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--worker",help=argparse.SUPPRESS)
    parser.add_argument("--server",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--gpu",help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = str(Path(args.output).resolve())
    if args.worker or args.server:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        worker = Worker(args.output)
        if args.server:
            for line in sys.stdin:
                message = json.loads(line)
                try:
                    for job in read(message["jobs"]):
                        worker.run(job)
                    write(message["completion"],{"complete":True})
                except Exception:
                    write(message["completion"],{"error":traceback.format_exc()})
                    raise
            return
        for job in read(args.worker):
            worker.run(job)
        return
    if (args.epochs < 1 or args.validate_every < 1 or len(args.seeds) != len(set(args.seeds))
            or len(args.gpus) != len(set(args.gpus))):
        parser.error("Require positive epoch budgets, distinct seeds, and distinct GPU IDs")
    plan = initialize(args)
    if args.report_only:
        report(args,plan)
    else:
        run(args,plan)


if __name__ == "__main__":
    main()
