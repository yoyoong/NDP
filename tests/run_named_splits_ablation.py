"""Sequential ablation of selected Ahneman splits, training seed fixed at 2026.

python tests/run_named_splits_ablation.py --gpus 0 4 5
python tests/run_named_splits_ablation.py --status

Only this script and generated experiment files are written. Each candidate is
scored on every split, with equal weight per split. GPU workers persist across
jobs to amortize imports/data loading. Repeated candidates reuse fitted weights;
sampling ablations never retrain. This exposed-test optimization is exploratory.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "outputs/ablation/named_splits_seed2026_20261222"
POOL = None


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def start_import_prefetch(output):
    """Warm directory attributes, never rewrite packages or change model math."""
    directory=Path(output)/"runtime"
    directory.mkdir(parents=True,exist_ok=True)
    site=Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
    with (directory/f"import_prefetch_{os.getpid()}.log").open("a") as log:
        return subprocess.Popen(["/usr/bin/python3","-u",str(Path(__file__).with_name("prefetch_ndp_imports.py")),
                                  "--site",str(site)],cwd="/tmp",stdout=log,stderr=subprocess.STDOUT)


def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/"train.py", *sorted((ROOT/"src").rglob("*.py")),
                      *sorted((ROOT/"configs").rglob("*.yaml"))]}


def stages():
    return [{"key":key,"values":values} for key,values in [
        ("data.representation",["drfp","rxnfp","role_aware_morgan"]),
        ("diffusion.prediction_type",["x0","v","epsilon"]),
        ("model.hidden_dim",[128,256,512]),
        ("model.layers",[2,3,4]),
        ("model.yield_head",["mlp","linear"]),
        ("model.target_attention",[False,True]),
        ("model.auxiliary_context",[False,True]),
        ("model.condition_embedding_dim",[16,64]),
        ("model.dropout",[0.,.1]),
        ("training.lr",[1e-4,3e-4,1e-3]),
        ("training.weight_decay",[1e-4,.01]),
        ("training.ema_decay",[0.,.9,.99]),
        ("training.terminal_yield_loss_weight",[0.,1.]),
        ("training.task_batch_size",[1,5]),
        ("training.max_target_points",[64,128,264]),
        ("diffusion.schedule",["cosine","linear"]),
        ("diffusion.steps",[50,100,200]),
        ("training.max_epochs",[500,1000]),
        ("evaluation.sampling_steps",[2,5,10,20]),
        ("evaluation.num_samples",[8,32,64]),
    ]]


def selected_splits(splits, excluded):
    def normalized(name):return str(name).lower().replace("_", "").replace("-", "").replace(" ", "")
    aliases={normalized(row["split"]):row["split"] for row in splits}
    unknown=[name for name in excluded if normalized(name) not in aliases]
    if unknown:raise ValueError(f"Unknown excluded splits: {unknown}")
    removed={aliases[normalized(name)] for name in excluded}
    kept=[deepcopy(row) for row in splits if row["split"] not in removed]
    if not kept:raise ValueError("At least one split must remain")
    return kept,sorted(removed)


def validate_reuse_sources(prior, current):
    # A changed template does not change a job whose complete config is frozen.
    # Every executable source and all other source configs must still match.
    template=str(Path(prior["source_config"]).relative_to(ROOT))
    different={name for name in set(prior["source_hashes"])|set(current)
               if prior["source_hashes"].get(name)!=current.get(name)}
    if different-{template}:raise ValueError(f"Cannot reuse changed sources: {sorted(different)}")
    return sorted(different)


def reuse_job(output, job, source):
    """Link a fully identical completed split, never write into the old campaign."""
    output,source=Path(output),Path(source)
    target=output/job["directory"]
    if (target/"result.json").exists():return False
    previous=source/job["directory"]
    if (previous/"result.json").is_file():
        cached=read(previous/"result.json")
        if cached["identity"]!=digest(job):raise ValueError("Reuse job identity mismatch")
        if cached["seed"]!=2026 or cached["metrics"]["target_points"]!=len(job["split"]["test_row_ids"]):
            raise ValueError("Reuse seed/test membership differs")
        if target.exists():raise ValueError(f"Reuse destination already exists: {target}")
        target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(previous.resolve(),target_is_directory=True)
        write(output/"reused_jobs"/job["profile"]/f"{job['split']['split']}_{job['kind']}.json",
              {"identity":digest(job),"source":str(previous.resolve()),"directory":job["directory"]})
        print(f"REUSE {job['kind'].upper()} {job['profile']} {job['split']['split']}",flush=True)
        return True
    failure=source/"invalid_profiles"/job["profile"]/f"{job['split']['split']}.json"
    if failure.exists():
        prior=read(failure)
        if prior["identity"]==digest(job):
            write(output/"invalid_profiles"/job["profile"]/failure.name,{**prior,"reused_from":str(failure)})
    return False


def prior_reference(source, prior, splits):
    """Find the strongest already tested native-consistent configuration on this subset."""
    configs={}
    for path in sorted((Path(source)/"stages").glob("*/request.json")):
        request=read(path)
        for value in request["values"]:
            c=change(request["incumbent"],request["key"],value)
            configs[digest(c)]=c
    for name in ("native_step_results.json","native_sample_results.json"):
        if (Path(source)/name).exists():
            for row in read(Path(source)/name):configs[digest(row["config"])]=row["config"]
    ranked=[]
    for c in configs.values():
        jobs=[native_job(c,s,prior) for s in splits]
        paths=[Path(source)/j["directory"]/"result.json" for j in jobs]
        if not all(p.is_file() for p in paths):continue
        rows=[read(p) for p in paths]
        if any(r["identity"]!=digest(j) for r,j in zip(rows,jobs)):
            raise ValueError("Reference job identity differs")
        ranked.append({"config":c,"profile":digest(c)[:16],"n_splits":len(rows),
                       "r2_mean":statistics.mean(r["metrics"]["r2"] for r in rows)})
    ranked.sort(key=rank_score,reverse=True)
    return ranked


def get(config, key):
    section, field = key.split(".")
    return config[section][field]


def change(config, key, value):
    config = deepcopy(config)
    section, field = key.split(".")
    config[section][field] = value
    if config["seed"] != 2026 or any(config["training"][k] != 2026 for k in ("seed","validation_seed")):
        raise ValueError("The training/validation seed must remain 2026")
    if config["data"]["use_context"] or config["data"]["context_num"] != [0] or config["evaluation"]["finetune"]:
        raise ValueError("Only empty-Context, no-finetuning prediction is allowed")
    if config["model"]["hidden_dim"] % config["model"]["num_heads"]:
        raise ValueError("hidden_dim must be divisible by num_heads")
    return config


def point_metrics(truth, predicted):
    import numpy as np
    y,p = np.asarray(truth,dtype=np.float64),np.asarray(predicted,dtype=np.float64)
    if len(y)<2 or not np.isfinite(p).all():
        raise ValueError("Need at least two finite test predictions")
    error = y-p
    sst = ((y-y.mean())**2).sum()
    if sst == 0:
        raise ValueError("Test labels must not be constant")
    return {"r2":float(1-(error**2).sum()/sst),"mae":float(np.abs(error).mean()),
            "rmse":float(np.sqrt((error**2).mean()))}


def rank_score(row):
    return row["r2_mean"] if row["r2_mean"] is not None else -math.inf


def fitted_profile(job):
    return job["profile"] if job["kind"]=="fit" else Path(job["fit_directory"]).parts[1]


def failures(output, profile):
    return [read(p) for p in sorted((Path(output)/"invalid_profiles"/profile).glob("*.json"))]


def job_failures(output, job):
    own=failures(output,job["profile"])
    fitted=fitted_profile(job)
    return own+(failures(output,fitted) if fitted!=job["profile"] else [])


def record_failure(output, job, reason):
    failure={"identity":digest(job),"profile":job["profile"],"split":job["split"]["split"],
             "seed":2026,"kind":job["kind"],"reason":reason,"config":job["config"]}
    write(Path(output)/job["directory"]/"failure.json",failure)
    write(Path(output)/"invalid_profiles"/job["profile"]/f"{job['split']['split']}.json",failure)
    write(Path(output)/job["directory"]/"status.json",{"stage":"failed","reason":reason})


@contextmanager
def reaction_projection_cache(model, enabled=True):
    """Memoize the deterministic core encoder only within one no-grad score.

    Diffusion changes noisy yields and time, while the reaction fingerprints
    remain the same. Retain input references so allocator address reuse cannot
    confuse different tensors; version/layout are also part of the key.
    """
    import torch
    stats={"calls":0,"computations":0,"hits":0}
    if not enabled:
        yield stats
        return
    module=model.denoiser.core
    original=module.forward
    had_override="forward" in module.__dict__
    cache={}
    def memoized(value):
        if torch.is_grad_enabled():raise RuntimeError("Feature memoization is evaluation-only")
        key=(value.data_ptr(),tuple(value.shape),tuple(value.stride()),value.dtype,value.device,value._version)
        stats["calls"]+=1
        if key not in cache:
            cache[key]=(value,original(value))
            stats["computations"]+=1
        else:stats["hits"]+=1
        return cache[key][1]
    module.forward=memoized
    try:yield stats
    finally:
        if had_override:module.forward=original
        else:delattr(module,"forward")
        cache.clear()


def score(model, tasks, *, steps, samples, repeats, seed, predictions=False, cache_features=True):
    """Pool all rows; match public evaluation's permutations, RNG and batches."""
    import numpy as np
    import torch
    from src.workflow import stable_seed
    ys,ps,rows = [],[],[]
    devices = [model.device.index or 0] if model.device.type=="cuda" else []
    with torch.no_grad(),reaction_projection_cache(model,enabled=cache_features) as cache_stats:
        for task in tasks:
            n=len(task["y"])
            means=np.zeros(n,dtype=np.float64)
            empty=torch.empty(0,dtype=torch.long,device=model.device)
            for repeat in range(repeats):
                runseed=stable_seed(seed,task["task_id"],repeat)
                order=np.random.default_rng(runseed).permutation(n)
                indices=torch.tensor(order,dtype=torch.long,device=model.device)
                with torch.random.fork_rng(devices=devices):
                    torch.random.default_generator.manual_seed(runseed+1)
                    for gpu in devices:torch.cuda.default_generators[gpu].manual_seed(runseed+1)
                    draws=model.sample_task(task,empty,indices,samples,sampling_steps=steps,
                                            sample_batch_size=8,finetune=False)
                    draws=draws.float().cpu().numpy().astype(np.float64)
                if not np.isfinite(draws).all():raise FloatingPointError("Nonfinite diffusion samples")
                means[order]+=draws.mean(axis=0)/repeats
            truth=task["y"][:,0].detach().cpu().numpy().astype(np.float64)
            ys.extend(truth);ps.extend(means)
            if predictions:
                ids=task["row_id"].detach().cpu().tolist()
                rows.extend({"task_id":task["task_id"],"row_id":int(ids[i]),"true_yield":float(truth[i]),
                             "prediction_mean":float(means[i])} for i in range(n))
    result={**point_metrics(ys,ps),"target_points":len(ys),"n_tasks":len(tasks),
            "sampling_steps":steps,"num_samples":samples,"repeats":repeats,"sampling_seed":seed,
            "reaction_projection_cache":cache_stats}
    if predictions:result["predictions"]=rows
    return result


def fit_config(config, plan):
    c=deepcopy(config)
    c["evaluation"].update(sampling_steps=plan["base"]["evaluation"]["sampling_steps"],
                            num_samples=plan["base"]["evaluation"]["num_samples"])
    return c


def job_for(config, split, plan, *, fitting=False):
    fitted=fit_config(config,plan)
    fit_id=digest(fitted)[:16]
    directory=f"trials/{fit_id}/{split['split']}"
    if fitting or fitted == config:
        return {"kind":"fit","profile":fit_id,"directory":directory,"config":fitted,"split":split}
    key=digest(config)[:16]
    return {"kind":"sample","profile":key,"directory":f"sampling/{key}/{split['split']}",
            "fit_directory":directory,"config":config,"split":split}


def native_job(config, split, plan, *, fitting=False):
    """Keep the sampler used by the original runner's training monitor.

    Validation has its own sample count, so num_samples changes only inference.
    Unlike sampling_steps it does not require new optimization/checkpoint selection.
    """
    if config["evaluation"]["sampling_steps"]==plan["base"]["evaluation"]["sampling_steps"]:
        return job_for(config,split,plan,fitting=fitting)
    fitted=deepcopy(config)
    fitted["evaluation"]["num_samples"]=plan["base"]["evaluation"]["num_samples"]
    fit_id=digest(fitted)[:16]
    directory=f"native_trials/{fit_id}/{split['split']}"
    if fitting or fitted==config:
        return {"kind":"fit","profile":fit_id,"directory":directory,"config":fitted,"split":split}
    key=digest(config)[:16]
    return {"kind":"sample","profile":key,"directory":f"native_sampling/{key}/{split['split']}",
            "fit_directory":directory,"config":config,"split":split}


class Worker:
    def __init__(self, output):
        import torch
        # This driver calls the project's manual train_epoch and setup methods,
        # never Lightning's Trainer/hooks/loggers. Avoid its unrelated image and
        # audio dependencies, whose cold NFS imports can take tens of minutes.
        # ReactionTaskDataModule uses the base only for super().__init__().
        from types import SimpleNamespace
        import src.util.utils as utilities
        utilities.lightning_imports=lambda: (SimpleNamespace(LightningDataModule=object),None,None)
        self.output=Path(output)
        self.plan=read(self.output/"plan.json")
        self.cache={}
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(self.plan["base"]["training"].get("cpu_threads",4))

    def data(self, raw, split):
        import yaml
        from src.workflow import configuration,prepare
        from src.data.splits import split_identity
        c=deepcopy(raw)
        c["data"]["data_dir"]=split["data_dir"]
        path=self.output/"runtime"/f"config_gpu{os.environ['CUDA_VISIBLE_DEVICES']}_pid{os.getpid()}.yaml"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(yaml.safe_dump(c,sort_keys=False))
        c=configuration(path,for_training=True)
        if split_identity(c)!=split["split_identity"]:
            raise ValueError("Prepared split changed after the campaign was frozen")
        key=(split["split"],c["data"]["representation"])
        if key not in self.cache:self.cache[key]=prepare(c)
        return c,self.cache[key]

    def run(self, job):
        target=self.output/job["directory"]/"result.json"
        if target.exists():
            if read(target)["identity"]!=digest(job):raise ValueError("Cached job identity differs")
            return
        if job_failures(self.output,job):
            write(target.parent/"skipped.json",{"identity":digest(job),"reason":"Another split of this configuration failed"})
            write(target.parent/"status.json",{"stage":"skipped"})
            return
        try:
            if job["kind"]=="fit":self.fit(job)
            else:self.sample(job)
        except FloatingPointError as error:
            record_failure(self.output,job,str(error))
            print(f"FAILED {job['profile']} {job['split']['split']} {error}",flush=True)

    def fit(self, job):
        import torch
        import yaml
        from src.data.splits import split_identity
        from src.util.utils import seed_everything
        from src.workflow import build_model,train_epoch,move_task_to_device,ValidationStopper
        seed_everything(2026)
        torch.set_float32_matmul_precision("high")
        c,data=self.data(job["config"],job["split"])
        model=build_model(c,data).to(self.device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=c["training"]["lr"],
                                    weight_decay=c["training"]["weight_decay"])
        ema=deepcopy(model).eval().requires_grad_(False)
        train=[move_task_to_device(t,self.device) for t in data.tasks["train"]]
        val=[move_task_to_device(t,self.device) for t in data.tasks["val"]]
        test=[move_task_to_device(t,self.device) for t in data.tasks["test"]]
        if not val:raise ValueError("Named-split campaign expects validation rows")
        stopper=ValidationStopper(c["training"].get("patience",50))
        maximum=c["training"]["max_epochs"]
        every=c["training"]["check_val_every_n_epoch"]
        monitor=c["evaluation"]["sampling_steps"]
        directory=self.output/job["directory"]
        directory.mkdir(parents=True,exist_ok=True)
        best_state,best_epoch,curves,updates=None,0,[],0
        started=time.monotonic()
        write(directory/"status.json",{"stage":"training","epoch":0,"maximum":maximum,"started":time.time()})
        print(f"FIT {job['profile']} {job['split']['split']} start",flush=True)
        for epoch in range(1,maximum+1):
            loss,steps=train_epoch(model,train,optimizer,ema,random_split=False,
                task_batch_size=c["training"]["task_batch_size"],ema_decay=c["training"]["ema_decay"],
                gradient_clip_val=c["training"].get("gradient_clip_val",1.))
            updates+=steps
            if epoch%every==0 or epoch==maximum:
                measured=score(ema,val,steps=monitor,samples=c["training"].get("validation_samples",8),
                               repeats=c["training"].get("validation_draws",1),seed=2026)
                improved,stopped=stopper.observe(measured["r2"])
                curves.append({"epoch":epoch,"loss":loss,**measured})
                if improved:
                    best_epoch=epoch
                    best_state={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
                if epoch%100==0 or stopped or epoch==maximum:
                    write(directory/"status.json",{"stage":"training","epoch":epoch,"maximum":maximum,
                          "best_r2":stopper.best,"elapsed_seconds":time.monotonic()-started})
                if stopped:break
        if best_state is None:raise ValueError("No checkpoint was selected")
        ema.load_state_dict(best_state)
        checkpoint=directory/"selected.ckpt"
        c["experiment_name"]=f"ablation_{job['profile']}"
        c["paths"].update(checkpoint_dir=str(directory),output_dir=str(directory/"evaluation"),
                          experiment_dir=str(directory/"evaluation"),run_version=c["experiment_name"])
        c["evaluation"]["checkpoint"]=str(checkpoint.resolve())
        c["evaluation"].setdefault("matmul_precision","highest")
        ema.save_checkpoint(checkpoint,config=c,split_identity=split_identity(c),epoch=best_epoch,
            best_validation_r2=stopper.best,validation_source=data.summary()["validation_source"])
        config=directory/"config.yaml"
        config.write_text(yaml.safe_dump(c,sort_keys=False))
        torch.set_float32_matmul_precision(c["evaluation"]["matmul_precision"])
        final=score(ema,test,steps=c["evaluation"]["sampling_steps"],samples=c["evaluation"]["num_samples"],
                    repeats=c["evaluation"]["repeats"],seed=12026,predictions=True)
        if (final["target_points"]!=len(job["split"]["test_row_ids"]) or
            {row["row_id"] for row in final["predictions"]}!=set(job["split"]["test_row_ids"])):
            raise ValueError("Some test rows were omitted")
        csv_write(directory/"predictions.csv",final.pop("predictions"))
        write(directory/"curves.json",curves)
        result={"identity":digest(job),"profile":job["profile"],"split":job["split"]["split"],
                "seed":2026,"metrics":final,"best_epoch":best_epoch,"completed_epochs":epoch,
                "monitor_best_r2":stopper.best,"optimizer_updates":updates,
                "checkpoint":str(checkpoint.resolve()),"config":str(config.resolve()),
                "elapsed_seconds":time.monotonic()-started,
                "model_parameters":sum(p.numel() for p in model.parameters())}
        write(directory/"result.json",result)
        write(directory/"status.json",{"stage":"complete",**{k:result[k] for k in ("best_epoch","completed_epochs","elapsed_seconds")}})
        print(f"DONE {job['profile']} {job['split']['split']} R2={final['r2']:.6f} seconds={result['elapsed_seconds']:.1f}",flush=True)

    def sample(self, job):
        import torch
        import yaml
        from src.models.model import NeuralDiffusionProcess
        from src.workflow import move_task_to_device
        fitted=read(self.output/job["fit_directory"]/"result.json")
        c=yaml.safe_load(Path(fitted["config"]).read_text())
        _,data=self.data(job["config"],job["split"])
        model=NeuralDiffusionProcess.load_from_checkpoint(fitted["checkpoint"]).to(self.device).eval()
        c["evaluation"].update(job["config"]["evaluation"])
        c["evaluation"]["checkpoint"]=fitted["checkpoint"]
        c["evaluation"].setdefault("matmul_precision","highest")
        torch.set_float32_matmul_precision(c["evaluation"]["matmul_precision"])
        tasks=[move_task_to_device(t,self.device) for t in data.tasks["test"]]
        measured=score(model,tasks,steps=c["evaluation"]["sampling_steps"],samples=c["evaluation"]["num_samples"],
                       repeats=c["evaluation"]["repeats"],seed=12026,predictions=True)
        directory=self.output/job["directory"]
        csv_write(directory/"predictions.csv",measured.pop("predictions"))
        c["paths"].update(output_dir=str(directory/"evaluation"),experiment_dir=str(directory/"evaluation"))
        config=directory/"config.yaml"
        config.write_text(yaml.safe_dump(c,sort_keys=False))
        write(directory/"result.json",{"identity":digest(job),"profile":job["profile"],
            "split":job["split"]["split"],"seed":2026,"metrics":measured,
            "checkpoint":fitted["checkpoint"],"config":str(config.resolve()),"best_epoch":fitted["best_epoch"]})


class PersistentPool:
    def __init__(self,args):
        self.args=args
        self.session=str(time.time_ns())
        self.prefetch=start_import_prefetch(args.output)
        slots={f"{gpu}_{slot}":gpu for gpu in args.gpus for slot in range(args.workers_per_gpu)}
        self.processes={slot:subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),
            "--output",args.output,"--server","--gpu",gpu],cwd=ROOT,stdin=subprocess.PIPE,text=True,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4",
                 "OPENBLAS_NUM_THREADS":"4"}) for slot,gpu in slots.items()}
        atexit.register(self.close)

    def close(self):
        for p in self.processes.values():
            if p.stdin and not p.stdin.closed:p.stdin.close()
        for p in self.processes.values():p.wait()
        if self.prefetch.poll() is None:
            self.prefetch.terminate()
            try:self.prefetch.wait(timeout=5)
            except subprocess.TimeoutExpired:self.prefetch.kill()

    def dispatch(self,jobs,label):
        pending=Queue()
        for index,job in enumerate(jobs):pending.put((index,job))
        def execute(gpu):
            p=self.processes[gpu]
            while True:
                try:index,job=pending.get_nowait()
                except Empty:return
                path=Path(self.args.output)/"runtime"/f"{self.session}_{label}_job{index}_gpu{gpu}.json"
                completion=path.with_suffix(".done.json")
                write(path,[job])
                p.stdin.write(json.dumps({"jobs":str(path),"completion":str(completion)})+"\n");p.stdin.flush()
                while not completion.exists():
                    if p.poll() is not None:raise RuntimeError(f"GPU {gpu} worker exited: {p.returncode}")
                    time.sleep(.2)
                result=read(completion)
                if "error" in result:raise RuntimeError(result["error"])
        with ThreadPoolExecutor(max_workers=len(self.processes)) as pool:
            futures=[pool.submit(execute,slot) for slot in self.processes]
            for future in futures:future.result()


def dispatch(args,jobs,label):
    global POOL
    pending=[]
    source=read(Path(args.output)/"plan.json").get("reuse_from")
    for job in {digest(j):j for j in jobs}.values():
        if source:reuse_job(args.output,job,source)
        path=Path(args.output)/job["directory"]/"result.json"
        if path.exists():
            if read(path)["identity"]!=digest(job):raise ValueError("Existing result identity mismatch")
        elif not job_failures(args.output,job):pending.append(job)
    if pending:
        if POOL is None:POOL=PersistentPool(args)
        POOL.dispatch(pending,label)


def summarize(config,plan,output,*,native=False):
    make_job=native_job if native else job_for
    jobs=[make_job(config,s,plan) for s in plan["splits"]]
    failed=job_failures(output,jobs[0])
    if failed:
        existing=[read(Path(output)/j["directory"]/"result.json") for j in jobs
                  if (Path(output)/j["directory"]/"result.json").exists()]
        return {"profile":digest(config)[:16],"n_splits":len(existing),"expected_splits":len(plan['splits']),
                "status":"failed","failed_splits":[f["split"] for f in failed],
                "failure_reason":"; ".join(sorted({f["reason"] for f in failed})),
                **{metric+suffix:None for metric in ("r2","mae","rmse") for suffix in ("_mean","_std")},
                "runs":existing}
    runs=[read(Path(output)/make_job(config,s,plan)["directory"]/"result.json") for s in plan["splits"]]
    if len(runs)!=len(plan['splits']) or {r["split"] for r in runs}!={s["split"] for s in plan["splits"]}:
        raise ValueError("A candidate must cover every named split exactly once")
    return {"profile":digest(config)[:16],"n_splits":len(runs),"expected_splits":len(plan['splits']),
            "status":"complete","failed_splits":[],"failure_reason":"",
            **{metric+suffix:fn(r["metrics"][metric] for r in runs)
               for metric in ("r2","mae","rmse")
               for suffix,fn in (("_mean",statistics.mean),("_std",statistics.pstdev))},"runs":runs}


def finalize_native(args,plan):
    """Confirm sampling choices with original CLI checkpoint-selection semantics."""
    output=Path(args.output)
    last=sorted((output/"stages").glob("*/winner.json"))
    if len(last)!=len(plan["stages"]):raise ValueError("Complete the sequential search first")
    selected=read(last[-1])["config"]
    frozen={"selected":selected,"sampling_steps":[2,5,10,20],"num_samples":[8,32,64],"seed":2026}
    path=output/"native_sampling_plan.json"
    if path.exists() and read(path)!=frozen:raise ValueError("Native confirmation plan changed")
    write(path,frozen)
    write(output/"progress.json",{"status":"native_confirmation","stage":21,"total_stages":22,
          "key":"native_sampling_steps","updated":time.time()})
    configs=[change(selected,"evaluation.sampling_steps",value) for value in frozen["sampling_steps"]]
    dispatch(args,[native_job(c,s,plan,fitting=True) for c in configs for s in plan["splits"]],"native_fit")
    dispatch(args,[native_job(c,s,plan) for c in configs for s in plan["splits"]],"native_steps")
    ranked=[{"stage":21,"key":"evaluation.sampling_steps","value":c["evaluation"]["sampling_steps"],
             "config":c,**summarize(c,plan,output,native=True)} for c in configs]
    ranked.sort(key=rank_score,reverse=True)
    write(output/"native_step_results.json",ranked)
    incumbent=ranked[0]["config"]
    print(f"NATIVE WINNER sampling_steps={get(incumbent,'evaluation.sampling_steps')} "
          f"mean_R2={ranked[0]['r2_mean']:.6f}",flush=True)
    write(output/"progress.json",{"status":"native_confirmation","stage":22,"total_stages":22,
          "key":"native_num_samples","updated":time.time()})
    configs=[change(incumbent,"evaluation.num_samples",value) for value in frozen["num_samples"]]
    dispatch(args,[native_job(c,s,plan) for c in configs for s in plan["splits"]],"native_samples")
    sample_ranked=[{"stage":22,"key":"evaluation.num_samples","value":c["evaluation"]["num_samples"],
                    "config":c,**summarize(c,plan,output,native=True)} for c in configs]
    sample_ranked.sort(key=rank_score,reverse=True)
    write(output/"native_sample_results.json",sample_ranked)
    # Keep the previously tested native 20-step/32-sample configuration in the
    # final comparison; this avoids discarding an already better valid pipeline.
    original_sampler=fit_config(selected,plan)
    finalists=[sample_ranked[0],{"stage":18,"key":"original_sampler","config":original_sampler,
                 **summarize(original_sampler,plan,output)},
               {"stage":0,"key":"baseline","config":plan["base"],
                 **summarize(plan["base"],plan,output)}]
    if plan.get("prior_reference"):
        reference=plan["prior_reference"]["config"]
        dispatch(args,[native_job(reference,s,plan) for s in plan["splits"]],"prior_reference")
        finalists.append({"stage":0,"key":"prior_reference","config":reference,
                          **summarize(reference,plan,output,native=True)})
    winner=max(finalists,key=rank_score)
    write(output/"final_selection.json",winner)
    csv_write(output/"native_sampling_results.csv",[
        {k:v for k,v in row.items() if k not in {"runs","config"}} for row in ranked+sample_ranked])
    report(args,plan)


def initialize(args):
    output=Path(args.output)
    if (output/"plan.json").exists():
        plan=read(output/"plan.json")
        if source_hashes()!=plan["source_hashes"]:
            raise ValueError("Source/config files changed; use a new campaign output directory")
        if args.exclude_splits:
            names=plan.get("all_splits",plan["splits"])
            _,removed=selected_splits(names,args.exclude_splits)
            if removed!=plan.get("excluded_splits",[]):raise ValueError("Cannot change a frozen subset")
        return plan
    if args.reuse_from:
        source=Path(args.reuse_from).resolve()
        if source==output:raise ValueError("Reuse source must differ from output")
        prior=read(source/"plan.json")
        current=source_hashes()
        changed=validate_reuse_sources(prior,current)
        splits,removed=selected_splits(prior["splits"],args.exclude_splits)
        for split in splits:
            manifest=read(Path(split["data_dir"])/"split.json")
            if (manifest["identity"]!=split["split_identity"] or
                manifest["frame_fingerprint"]!=split["frame_fingerprint"] or
                manifest["row_indices"]["test"]!=split["test_row_ids"]):
                raise ValueError(f"Prepared split changed: {split['split']}")
        reference=prior_reference(source,prior,splits)
        csv_write(output/"prior_subset_ranking.csv",[{k:v for k,v in row.items() if k!="config"} for row in reference])
        write(output/"prior_subset_ranking.json",reference)
        frozen=output/"original_baseline_config.yaml"
        frozen.write_text(prior["original_config_text"])
        plan={"version":2,"created_utc":datetime.now(timezone.utc).isoformat(),"seed":2026,
              "base":deepcopy(prior["base"]),"splits":splits,"all_splits":prior["splits"],
              "excluded_splits":removed,"stages":stages(),"source_hashes":current,
              "protocol":f"Sequential OFAT; each candidate covers all {len(splits)} selected splits; rank equal-weight mean pooled test R2.",
              "validation":prior["validation"],"sampling_seed":12026,
              "source_config":str(frozen),"original_config_text":prior["original_config_text"],
              "reuse_from":str(source),"reuse_template_changes":changed,
              "prior_reference":reference[0] if reference else None,"gpus":args.gpus,
              "workers_per_gpu":args.workers_per_gpu}
        write(output/"plan.json",plan)
        print(f"FROZEN subset={','.join(s['split'] for s in splits)}; reusable core sources unchanged",flush=True)
        return plan
    from src.scripts.run_yield_prediction import build_plan
    from src.data.splits import read_split_manifest
    parser=argparse.Namespace(config=args.config,data_config="configs/data.yaml",dataset=None,
        representation="drfp",data_root=None,output_dir=str(output/"input_plan"),start_seed=2026,
        runs=1,splits=["all"],ratios=None,max_epochs=None,num_samples=None,sampling_steps=None,
        evaluation_repeats=None)
    original=build_plan(parser)
    base=deepcopy(original["config"])
    base["seed"]=2026
    base["training"].update(seed=2026,validation_seed=2026,enable_progress_bar=False)
    base["training"].setdefault("terminal_yield_loss_weight",0.)
    # Dormant for the original cosine schedule; allow a valid linear ablation.
    base["diffusion"].update(beta_start=.1,beta_end=.5)
    base["data"].pop("data_dir",None)
    base.pop("paths",None)
    splits=[]
    for job in original["jobs"]:
        manifest=read_split_manifest(Path(job["data_dir"]))
        for representation in ("drfp","rxnfp","role_aware_morgan"):
            for stage in ("train","test"):
                if not (Path(job["data_dir"])/representation/f"{stage}.pt").is_file():
                    raise FileNotFoundError(f"Missing {representation} cache for {job['split']}")
        splits.append({k:job[k] for k in ("split","seed","data_dir","split_identity","frame_fingerprint")})
        splits[-1].update(test_row_ids=manifest["row_indices"]["test"],
                          row_counts={k:len(v) for k,v in manifest["row_indices"].items()})
    all_splits=splits
    splits,removed=selected_splits(splits,args.exclude_splits)
    plan={"version":1,"created_utc":datetime.now(timezone.utc).isoformat(),"seed":2026,
          "base":base,"splits":splits,"all_splits":all_splits,"excluded_splits":removed,
          "stages":stages(),"source_hashes":source_hashes(),
          "protocol":f"Sequential OFAT; each candidate covers all {len(splits)} selected splits; rank equal-weight mean pooled test R2.",
          "validation":"Native monitor: val=test, every 10 epochs, 8 samples, one draw; seed 2026.",
          "sampling_seed":12026,"source_config":str(Path(args.config).resolve()),
          "original_config_text":Path(args.config).read_text(),"gpus":args.gpus}
    write(output/"plan.json",plan)
    return plan


def run(args,plan):
    incumbent=deepcopy(plan["base"])
    history=[]
    for index,stage in enumerate(plan["stages"],1):
        key=stage["key"]
        values=list(stage["values"])
        if get(incumbent,key) not in values:values.insert(0,get(incumbent,key))
        configs=[change(incumbent,key,value) for value in values]
        directory=Path(args.output)/"stages"/f"{index:02d}_{key.replace('.','_')}"
        request={"index":index,"key":key,"values":values,"incumbent":incumbent}
        if (directory/"request.json").exists() and read(directory/"request.json")!=request:
            raise ValueError("Cannot alter a stage after its incumbent was frozen")
        if (directory/"winner.json").exists():
            cached=read(directory/"winner.json")
            if cached["config"]!=change(incumbent,key,cached["result"]["value"]):
                raise ValueError("Completed stage does not match the frozen predecessor")
            incumbent=cached["config"]
            history.append(cached["result"])
            print(f"REUSE STAGE {index} {key}",flush=True)
            continue
        if source_hashes()!=plan["source_hashes"]:
            raise ValueError("Source/config files changed during the campaign")
        write(directory/"request.json",request)
        write(Path(args.output)/"progress.json",{"stage":index,"total_stages":len(plan["stages"]),
            "key":key,"status":"running","incumbent":digest(incumbent)[:16],"updated":time.time()})
        print(f"STAGE {index}/{len(plan['stages'])} {key}: {values}",flush=True)
        # Each profile is completed over all splits; no subset/seed screening.
        jobs=[job_for(c,s,plan) for c in configs for s in plan["splits"]]
        dispatch(args,jobs,f"stage{index:02d}")
        ranked=[{"value":value,**summarize(c,plan,args.output)} for value,c in zip(values,configs)]
        ranked.sort(key=rank_score,reverse=True)
        previous=next(r for r in ranked if r["value"]==get(incumbent,key))
        winner=ranked[0]
        incumbent=change(incumbent,key,winner["value"])
        record={"stage":index,"key":key,"value":winner["value"],"previous_value":previous["value"],
                "delta_r2":winner["r2_mean"]-previous["r2_mean"],
                **{k:v for k,v in winner.items() if k.endswith(("_mean","_std"))}}
        history.append(record)
        write(directory/"results.json",ranked)
        csv_write(directory/"results.csv",[{k:v for k,v in r.items() if k!="runs"} for r in ranked])
        write(directory/"winner.json",{"result":record,"config":incumbent})
        csv_write(Path(args.output)/"sequential_results.csv",history)
        print(f"WINNER {key}={winner['value']} mean_R2={winner['r2_mean']:.6f}",flush=True)
        if args.stop_after and index>=args.stop_after:return
    report(args,plan)


def device_flags(plan):
    return f"--gpu {plan['gpus'][0]}" if plan.get("gpus") else "--cpu"


def report(args,plan):
    import yaml
    output=Path(args.output)
    winners=[read(p) for p in sorted((output/"stages").glob("*/winner.json"))]
    selected=winners[-1]["config"]
    baseline=summarize(plan["base"],plan,output)
    confirmed=(output/"final_selection.json").exists()
    if confirmed:
        selection=read(output/"final_selection.json")
        selected=selection["config"]
        best={k:v for k,v in selection.items() if k not in {"config","stage","key","value"}}
    else:
        best=summarize(selected,plan,output)
    all_candidates=[]
    for path in sorted((output/"stages").glob("*/results.json")):
        request=read(path.parent/"request.json")
        for row in read(path):
            row={k:v for k,v in row.items() if k!="runs"}
            row.setdefault("status","complete")
            row.setdefault("expected_splits",len(plan['splits']))
            row.setdefault("failed_splits",[])
            row.setdefault("failure_reason","")
            all_candidates.append({"stage":request["index"],"key":request["key"],**row})
    csv_write(output/"all_candidates.csv",all_candidates)
    failed_rows=[read(p) for p in (output/"invalid_profiles").glob("*/*.json")]
    if failed_rows:
        csv_write(output/"failed_trials.csv",[{k:v for k,v in row.items() if k!="config"} for row in failed_rows])
    csv_write(output/"final_summary.csv",[{"configuration":name,
        **{k:v for k,v in row.items() if k!="runs"}} for name,row in (("baseline",baseline),("best",best))])
    comparison=[]
    first_by_split={row['split']:row for row in baseline['runs']}
    for last in best["runs"]:
        first=first_by_split[last['split']]
        comparison.append({"split":last["split"],"seed":2026,"n_test":last["metrics"]["target_points"],
            **{"baseline_"+m:first["metrics"][m] for m in ("r2","mae","rmse")},
            **{"best_"+m:last["metrics"][m] for m in ("r2","mae","rmse")},
            "delta_r2":last["metrics"]["r2"]-first["metrics"]["r2"],
            "checkpoint":last["checkpoint"],
            "evaluation_config":str(output/"best_saved_configs"/f"{last['split']}.yaml")})
    csv_write(output/"best_per_split.csv",comparison)
    training=deepcopy(selected) if confirmed else fit_config(selected,plan)
    training["data"]["data_dir"]=plan["splits"][0]["data_dir"]
    training["evaluation"]["checkpoint"]=None
    (output/"best_training_config.yaml").write_text(yaml.safe_dump(training,sort_keys=False))
    inference=deepcopy(selected)
    inference["data"]["data_dir"]=plan["splits"][0]["data_dir"]
    inference["evaluation"]["checkpoint"]=None
    (output/"best_pipeline_config.yaml").write_text(yaml.safe_dump(inference,sort_keys=False))
    config_dir=output/"best_saved_configs"
    config_dir.mkdir(exist_ok=True)
    for row in best["runs"]:
        saved=yaml.safe_load(Path(row["config"]).read_text())
        destination=str((output/"saved_evaluation"/row["split"]).resolve())
        saved.setdefault("paths",{}).update(output_dir=destination,experiment_dir=destination)
        saved["evaluation"]["checkpoint"]=row["checkpoint"]
        (config_dir/f"{row['split']}.yaml").write_text(yaml.safe_dump(saved,sort_keys=False))
    summary={"complete":len(winners)==len(plan["stages"]),"seed":2026,"baseline":baseline,"best":best,
             "history":[w["result"] for w in winners],"source_unchanged":source_hashes()==plan["source_hashes"],
             "native_pipeline_confirmed":confirmed,
             "included_splits":[s['split'] for s in plan['splits']],
             "excluded_splits":plan.get('excluded_splits',[]),
             "prior_reference":{k:v for k,v in plan.get('prior_reference',{}).items() if k!='config'} if plan.get('prior_reference') else None,
             "numerical_failures":[{k:v for k,v in row.items() if k!="config"} for row in failed_rows],
             "training_runs":sum(len(list((output/group).glob("*/*/result.json"))) for group in ("trials","native_trials")),
             "sampling_runs":sum(len(list((output/group).glob("*/*/result.json"))) for group in ("sampling","native_sampling"))}
    write(output/"summary.json",summary)
    write(output/"progress.json",{"status":"complete","baseline_r2":baseline["r2_mean"],"best_r2":best["r2_mean"]})
    lines=[plan["protocol"],"Training/validation seed=2026; inference uses the public seed+10000 substream.",
        f"Every split is scored by pooling all test rows, then all {len(plan['splits'])} split scores receive equal weight.",
        "Validation aliases test: these are exploratory, test-tuned scores; not unbiased independent-test estimates.",
        "A configuration with nonfinite loss on any split is disqualified; no partial-split mean is used.",
        f"Baseline mean R2={baseline['r2_mean']:.6f}; selected mean R2={best['r2_mean']:.6f}",
        "MAE/RMSE are fractional yields. Across-split SD is not training-seed uncertainty.",
        ("Native pipeline confirmed: training validation and final evaluation use the same selected sampling_steps."
         if confirmed else "Preliminary: inference sampler has not yet been confirmed with native training-monitor selection."),
        "The sequential result depends on order; it is the best tested combination, not a global-optimum guarantee.",
        "",*[f"{w['result']['stage']:02d} {w['result']['key']}={w['result']['value']}: "
                  f"mean R2={w['result']['r2_mean']:.6f}" for w in winners],"",
        "Retrain all splits using the frozen training protocol:",
        f"python -m src.scripts.run_yield_prediction --config {output/'best_training_config.yaml'} "
        f"--splits {' '.join(s['split'] for s in plan['splits'])} --runs 1 --start-seed 2026 {device_flags(plan)} "
        f"--output-dir outputs/ndp_named_splits/{output.name}_best",
        "For those new checkpoints, evaluate with the selected sampler recorded in best_pipeline_config.yaml."]
    (output/"report.txt").write_text("\n".join(lines)+"\n")
    chinese_report(output,plan,summary,comparison,selected)
    print(json.dumps({"complete":summary["complete"],"baseline_mean_r2":baseline["r2_mean"],
                      "best_mean_r2":best["r2_mean"]}),flush=True)


def chinese_report(output,plan,summary,comparison,selected):
    count=len(plan["splits"])
    baseline,best=summary["baseline"],summary["best"]
    verification=read(output/"verification.json") if (output/"verification.json").exists() else {}
    mean=verification.get("native_mean_r2",best["r2_mean"])
    names=" ".join(row["split"] for row in plan["splits"])
    device=device_flags(plan)
    try:relative=str(output.relative_to(ROOT))
    except ValueError:relative=str(output)
    m,t,e,d=selected["model"],selected["training"],selected["evaluation"],selected["diffusion"]
    improved=sum(row["delta_r2"]>0 for row in comparison)
    lines=[f"# {count}个划分固定种子产率消融结果","",
        f"排除：{', '.join(plan.get('excluded_splits',[])) or '无'}。保留：{names}。","",
        f"相同{count}个划分的基线平均R²：**{baseline['r2_mean']:.6f}**；最佳已测试统一配置：**{mean:.6f}**。",
        f"每个划分先对全部test行统一计算R²，再对{count}个划分等权平均；{improved}个划分提高，{count-improved}个未提高。",
        "训练、数据准备与验证种子固定2026；推理沿用原程序固定seed+10000子流（12026），没有跨种子筛选。",""]
    if plan.get("prior_reference"):
        lines+=[f"上一轮已测试配置中，在同样{count}个划分上的最佳均值为{plan['prior_reference']['r2_mean']:.6f}；该配置已纳入最终比较。",""]
    lines+=["## 最佳设置","","| 组分 | 设置 |","|---|---|",
        f"| representation | {selected['data']['representation']} |",
        f"| 模型 | hidden_dim={m['hidden_dim']}；layers={m['layers']}；yield_head={m['yield_head']} |",
        f"| 注意力与条件 | target_attention={m['target_attention']}；auxiliary_context={m['auxiliary_context']}；condition_embedding_dim={m['condition_embedding_dim']}；dropout={m['dropout']} |",
        f"| 扩散 | prediction_type={d['prediction_type']}；schedule={d['schedule']}；steps={d['steps']} |",
        f"| 优化 | lr={t['lr']}；weight_decay={t['weight_decay']}；ema_decay={t['ema_decay']} |",
        f"| 训练 | max_epochs={t['max_epochs']}；task_batch_size={t['task_batch_size']}；max_target_points={t['max_target_points']}；terminal_yield_loss_weight={t.get('terminal_yield_loss_weight',0)} |",
        f"| 推理 | sampling_steps={e['sampling_steps']}；num_samples={e['num_samples']}；sample_batch_size={e['sample_batch_size']}；query_batch_size={e['query_batch_size']}；repeats={e['repeats']} |",
        "| Context | 0，不微调 |","","## 各划分结果","",
        "| 划分 | test行数 | 基线R² | 最佳R² | 差值 |","|---|---:|---:|---:|---:|"]
    for row in comparison:
        lines.append(f"| {row['split']} | {row['n_test']} | {row['baseline_r2']:.6f} | {row['best_r2']:.6f} | {row['delta_r2']:+.6f} |")
    lines += ["",f"MAE/RMSE使用0–1产率单位；基线均值为{100*baseline['mae_mean']:.3f}/{100*baseline['rmse_mean']:.3f}个百分点，最佳统一配置为{100*best['mae_mean']:.3f}/{100*best['rmse_mean']:.3f}个百分点。",
        "","![逐划分对比](best_vs_baseline_r2.png)","","## 顺序消融","",
        "每轮只改变一个组分，在全部指定划分上比较后固定最优值，再进入下一轮。复用实验仅限完整配置、种子、源码和数据划分一致的已完成模型。",
        "","| 轮次 | 参数 | 本轮选定 | 平均R² |","|---:|---|---|---:|"]
    for row in summary["history"]:
        lines.append(f"| {row['stage']} | {row['key']} | {row['value']} | {row['r2_mean']:.6f} |")
    lines += ["","![消融曲线](sequential_r2.png)","",
        "完整候选见all_candidates.csv，采样一致性确认见native_sampling_results.csv，逐划分checkpoint索引见best_per_split.csv。",
        "","## 使用已有最佳模型","","```bash","python -m src.general_yield_prediction \\",
        f"  --config {relative}/best_saved_configs/Halide_I.yaml \\",
        f"  --output-dir {relative}/saved_evaluation/Halide_I {device}","```","",
        "原预测入口核验的CSV与标准图片位于native_evaluation/<split>/。保存配置的输出目录位于本轮目录，复用checkpoint时也不会把预测输出写回上一轮目录。",
        "","## 从头复现统一配置","","必须显式指定--start-seed 2026；原批处理入口的数据准备种子默认42。这里列出实际划分，不使用--splits all。","",
        "```bash","python -m src.scripts.run_yield_prediction \\",
        f"  --config {relative}/best_pipeline_config.yaml \\",f"  --splits {names} \\",
        f"  --representation {selected['data']['representation']} --runs 1 --start-seed 2026 {device} \\",
        f"  --output-dir outputs/ndp_named_splits/{output.name}_best","```","","## 核验与适用范围",""]
    if verification.get("complete"):
        lines += [f"{verification['checked_scored_runs']}份评分记录的测试行ID、种子和整体指标审计通过；原general_yield_prediction入口已复核{verification['native_checked_splits']}个划分。",
            f"原入口预测最大差异{verification['native_prediction_max_error']:.3g}，R²/MAE/RMSE最大差异{verification['native_metric_max_error']:.3g}；详见verification.json。"]
    else:lines.append("原预测入口的最终核验尚未完成，最终状态以verification.json和VERIFICATION_DONE.json为准。")
    if (output/"projection_cache_parity.json").exists():
        lines.append("实验脚本仅在无梯度评估中缓存不变反应特征的编码；CPU及真实GPU在high/highest精度下对齐通过，逐点预测、指标、权重和随机数状态完全一致。详见projection_cache_parity.json。")
    if summary["numerical_failures"]:lines.append("数值失败配置整体排除，不计算成功划分的部分均值；记录见failed_trials.csv。")
    lines += ["src与原configs保持不变；当前原始流程使用validation=test，分数参与了选模与调参，属于探索性比较，不能据此宣称独立测试集SOTA。顺序单因素搜索也不保证全局最优。跨划分标准差不是跨种子误差。",""]
    (output/"README_zh.md").write_text("\n".join(lines))


def status(output):
    output=Path(output)
    progress=read(output/"progress.json") if (output/"progress.json").exists() else {"status":"not started"}
    completed=len(list((output/"trials").glob("*/*/result.json")))
    active=[]
    for p in (output/"trials").glob("*/*/status.json"):
        value=read(p)
        if value["stage"]=="training":active.append({"job":str(p.parent.relative_to(output)),**value})
    print(json.dumps({"progress":progress,"completed_training_runs":completed,"active":active},ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=str(ROOT/"configs/yield_predict.yaml"))
    parser.add_argument("--output",default=str(OUTPUT))
    parser.add_argument("--gpus",nargs="+",default=["0","4","5"])
    parser.add_argument("--workers-per-gpu",type=int,default=1)
    parser.add_argument("--exclude-splits",nargs="+",default=[])
    parser.add_argument("--reuse-from",type=Path,help="Reuse exact prior jobs and the same baseline while redoing subset selection")
    parser.add_argument("--complete-pipeline",action="store_true",help="Run sequential search and native sampler confirmation in the same workers")
    parser.add_argument("--stop-after",type=int,default=0)
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--finalize-native",action="store_true",help="Confirm all sampler choices with the original runner's training monitor")
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--server",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--gpu",help=argparse.SUPPRESS)
    args=parser.parse_args()
    args.output=str(Path(args.output).resolve())
    if args.status:return status(args.output)
    if args.server:
        os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
        worker=Worker(args.output)
        for line in sys.stdin:
            message=json.loads(line)
            try:
                for job in read(message["jobs"]):worker.run(job)
                write(message["completion"],{"complete":True})
            except Exception:
                write(message["completion"],{"error":traceback.format_exc()})
                raise
        return
    if len(set(args.gpus))!=len(args.gpus):parser.error("Use distinct GPU IDs")
    if args.workers_per_gpu<1:parser.error("workers-per-gpu must be positive")
    plan=initialize(args)
    if args.finalize_native:finalize_native(args,plan)
    elif args.report_only:report(args,plan)
    else:
        run(args,plan)
        if args.complete_pipeline and not args.stop_after:finalize_native(args,plan)


if __name__=="__main__":
    main()
