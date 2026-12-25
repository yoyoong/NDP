"""Shared setup, training, validation, and evaluation workflows.

CLI argument handling stays in train.py and the task commands under src/.
Models, datasets, and metric/report implementations live in their own packages.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data.dataset import ReactionTaskDataModule, resolve_dataset_config
from src.data.context import configured_context, context_levels, context_size
from .models.model import NeuralDiffusionProcess
from .models.adaptation import finetune_options
from .metrics.regression import point_regression_metrics, regression_metrics
from .metrics.reporting import METRICS, CONTEXT_COLUMNS, aggregate_task_predictions
from .util.artifacts import ROOT, local_path, validate_experiment_name, versioned_name
from .util.utils import lightning_imports, load_config, save_config


# Run configuration, preprocessing, and checkpoint loading.
def prediction_config(config):
    """Keep saved run inputs while discarding supervision/adaptation settings."""
    config=deepcopy(config)
    data=config.get("data",{})
    for key in list(data):
        if key in {"use_context","min_context"} or key.startswith("context_"):
            data.pop(key)
    training=config.get("training",{})
    for key in list(training):
        if key.startswith("validation_context") or key=="max_context_points":
            training.pop(key)
    evaluation=config.setdefault("evaluation",{})
    for key in list(evaluation):
        if key.startswith("finetune"):
            evaluation.pop(key)
    return config


def configuration(path,mode=None,*,for_training=False,data_dir=None,representation=None,prediction_only=False):
    """Select the same prepared directory for training and evaluation."""
    config=load_config(path)
    if prediction_only:
        config=prediction_config(config)
    for key,value in (("data_dir",data_dir),("representation",representation)):
        if value is not None:
            config.setdefault("data",{})[key]=value
    if not config.get("data",{}).get("data_dir"):
        raise ValueError("Set data.data_dir to a prepared split, e.g. data/buchwald_hartwig_ahneman/Random_split_70_30/Random1; "
                         "prepare it first with python -m src.data.prepare_data --config configs/data.yaml")
    config=resolve_dataset_config(config)
    minimum=config["data"].get("min_task_size",1)
    if isinstance(minimum,bool) or not isinstance(minimum,int) or minimum<1:
        raise ValueError("data.min_task_size must be a positive integer")
    if not prediction_only and config.get("model",{}).get("yield_head")=="mlp":
        config.setdefault("evaluation",{}).setdefault("finetune_prior_strength",0.0)
        config["evaluation"].setdefault("finetune_objective","trajectory")
    if not prediction_only:
        config.setdefault("evaluation",{}).update(finetune_options(config.get("evaluation",{})))
    if mode is not None:
        config["diffusion"]["mode"]=mode
    if config["data"]["processor"] == "uspto_yield" and config["diffusion"]["mode"] != "yield":
        raise ValueError("USPTO grams/subgrams supports diffusion.mode=yield: the source tables "
                         "do not separately annotate condition fields for joint generation")
    if config["data"].get("representation") == "role_transfer":
        if config["diffusion"]["mode"] != "yield" or config["data"]["use_context"] or minimum != 1:
            raise ValueError("role_transfer requires yield mode, all rows and no context")
        if for_training and "selection" not in config and "max_profile_weight" not in config["model"]:
            raise ValueError("Use the fixed OOD parameters or a training-only selection grid")
        for key in ("steps", "batch_size"):
            value = config["training"].get(key)
            if type(value) is not int or value < 1:
                raise ValueError(f"training.{key} must be a positive integer")
    elif for_training:
        training=config["training"]
        alias=training.pop("validate_every_n_epochs",None)
        if alias is not None:
            if "check_val_every_n_epoch" in training and training["check_val_every_n_epoch"]!=alias:
                raise ValueError("Conflicting validation epoch intervals")
            training["check_val_every_n_epoch"]=alias
        if {"steps","validate_every"}&training.keys():
            raise ValueError("Epoch-based training uses training.max_epochs and "
                             "training.check_val_every_n_epoch; remove steps/validate_every")
        for key in ["max_epochs","check_val_every_n_epoch","task_batch_size","log_every_n_steps"]:
            value=training.get(key,1 if key!="max_epochs" else None)
            if isinstance(value,bool) or not isinstance(value,int) or value<1:
                raise ValueError(f"training.{key} must be a positive integer")
            training[key]=value
        patience=training.get("patience",50)
        if patience is not None and (isinstance(patience,bool) or not isinstance(patience,int) or patience<0):
            raise ValueError("training.patience must be a nonnegative integer or null")
        training["patience"]=patience
        aggregation=training.setdefault("validation_aggregation","predictions")
        if aggregation not in {"metrics","predictions"}:
            raise ValueError("training.validation_aggregation must be metrics or predictions")
        if "seed" in training:
            seed=training["seed"]
            if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
                raise ValueError("training.seed must be an integer in [0, 2**32)")
    if config["diffusion"].get("mode")=="joint":
        if config["features"]["inputs"].get("include_conditions",True):
            raise ValueError("Joint generation requires features.inputs.include_conditions: false; "
                             "unknown reaction conditions must not enter the fixed fingerprint")
        if for_training and config["data"]["split_method"]=="random":
            raise ValueError("Joint training requires data.data_dir to select a prepared "
                             "OOD split by reactants, catalyst, or another field")
        unsupported=set(config["data"]["categorical_conditions"])-{"ligand","base","solvent","additive","reagent","catalyst"}
        if unsupported:
            raise ValueError(f"Joint condition generation keeps substrates fixed; remove substrate targets {sorted(unsupported)} or use an OOD split with ood_type: reactants")
    for key in ["checkpoint_dir","output_dir"]:
        local_path(config["paths"][key])
    for key in ["split_csvs","embedding_caches"]:
        for path in config["paths"][key].values():
            local_path(path)
    return config


def prepare(config,preprocessing=None,*,rebuild_cache=False):
    if not config.get("data",{}).get("data_dir"):
        raise ValueError("Training/evaluation requires data.data_dir; run src.data.prepare_data first")
    data=ReactionTaskDataModule(config,preprocessing=preprocessing,rebuild_cache=rebuild_cache)
    data.setup()
    config.update(data.config)
    return data


def preprocessing(data):
    return {"vocabs":deepcopy(data.vocabs),"continuous_stats":deepcopy(data.continuous_stats),
            "continuous_columns":list(data.continuous_columns),"feature_metadata":data.feature_metadata,
            "allowed_category_ids":{n:sorted({int(v) for task in data.tasks["train"]
                for v in task["categorical"][n].unique().tolist()}) for n in data.vocabs}}


def build_model(config,data):
    if config["data"].get("representation") == "role_transfer":
        return NeuralDiffusionProcess.from_yield_task(data.tasks["train"][0], config, data.profiles)
    kind, levels = configured_context(config)
    if not config["data"].get("use_context", True) or config["data"]["split_method"] == "random":
        levels = [0]
    return NeuralDiffusionProcess(config["model"],config["diffusion"],config["training"],data.vocab_sizes,
        config["data"]["categorical_conditions"],data.continuous_dim,data.feature_dim,
        context_type=kind, context_num=levels,
        min_context=int(config["data"].get("min_context",1)),evaluation_cfg=config["evaluation"],
        feature_metadata=data.feature_metadata,preprocessing=preprocessing(data))


def load_run(config_path,checkpoint=None,device="cpu",*,prediction_only=False):
    config=configuration(config_path,prediction_only=True) if prediction_only else configuration(config_path)
    precision=config.get("evaluation",{}).get("matmul_precision")
    if precision is not None:
        if precision not in {"highest","high","medium"}:
            raise ValueError("evaluation.matmul_precision must be highest, high or medium")
        torch.set_float32_matmul_precision(precision)
    checkpoint=checkpoint or config["evaluation"]["checkpoint"]
    model=NeuralDiffusionProcess.load_from_checkpoint(checkpoint,map_location="cpu").to(device).eval()
    from src.data.splits import split_identity
    checkpoint_data=torch.load(checkpoint,map_location="cpu",weights_only=False)
    saved_identity=checkpoint_data.get("split_identity")
    if "fold" in checkpoint_data:
        from src.data.splits import read_split_manifest
        fold = checkpoint_data["fold"]
        rows = read_split_manifest(config["data"]["data_dir"])["row_indices"]
        if (fold["split"] != config["data"]["split_id"] or fold["train_ids"] != rows["train"]
                or fold["test_ids"] != rows["test"]):
            raise ValueError("Reproduction fold does not match the selected prepared split")
    saved_config=checkpoint_data.get("config")
    if saved_identity is None and isinstance(saved_config,dict):
        saved_config=deepcopy(saved_config)
        saved_config.get("evaluation",{}).pop("embedding_dir",None)
        saved_identity=split_identity(resolve_dataset_config(saved_config))
    if isinstance(saved_config,dict) and saved_config["data"].get("min_task_size",1)!=config["data"].get("min_task_size",1):
        raise ValueError("data.min_task_size differs from the checkpoint's training configuration")
    del checkpoint_data
    if saved_identity is not None and saved_identity!=split_identity(config):
        raise ValueError("data.data_dir does not match the checkpoint's training split; "
                         "select its corresponding checkpoint and saved config")
    if config["diffusion"]["mode"]!=model.mode:
        raise ValueError("Checkpoint diffusion mode differs from config")
    use_profiles = config["data"].get("representation") == "role_transfer"
    if use_profiles != ("encoder" in (model.preprocessing or {})):
        raise ValueError("Checkpoint and config disagree on role transfer")
    data=prepare(config,model.preprocessing)
    if use_profiles:
        return config, data, model
    if model.hparams["feature_metadata"]!=data.feature_metadata:
        raise ValueError("Checkpoint feature signature differs; use the run's saved config")
    if data.vocab_sizes!=model.vocab_sizes or list(config["data"]["categorical_conditions"])!=model.names:
        raise ValueError("Checkpoint category schema differs")
    if config["data"]["continuous_conditions"]!=model.preprocessing["continuous_columns"]:
        # Data sources may omit requested continuous columns, e.g. Perera.
        if data.continuous_columns!=model.preprocessing["continuous_columns"]:
            raise ValueError("Checkpoint continuous schema differs")
    return config,data,model


# Training artifacts, logging, progress, and early stopping.
@dataclass
class RunPaths:
    checkpoints: Path
    output: Path
    version: str
    last: Path

    def weight(self, name):
        return self.checkpoints / versioned_name(name, self.version)

    def artifact(self, name):
        return self.output / name


def _validate_overwrite_split(config, checkpoints, version):
    """Reuse a named run only when its saved artifacts describe the same split."""
    from src.data.splits import split_identity

    current_identity = split_identity(config)
    for name in ("last.ckpt", "best.ckpt", "config.yaml", "best.yaml"):
        path = checkpoints / versioned_name(name, version)
        if not path.is_file():
            continue
        if path.suffix == ".ckpt":
            payload = torch.load(path, map_location="cpu", weights_only=False)
            saved_identity = payload.get("split_identity")
            saved_config = payload.get("config")
        else:
            saved_identity = None
            saved_config = load_config(path)
        if saved_identity is None and isinstance(saved_config, dict):
            saved_identity = split_identity(resolve_dataset_config(saved_config))
        if saved_identity is None:
            continue
        if saved_identity != current_identity:
            raise ValueError(f"Cannot overwrite experiment {version!r}: its saved data split differs from data.data_dir")
        return
    raise ValueError(f"Cannot verify the saved data split for experiment {version!r}; use a different experiment name")


def run_paths(config, args):
    checkpoints = local_path(args.checkpoint_dir or config["paths"]["checkpoint_dir"])
    experiment = validate_experiment_name(config["experiment_name"]) if "experiment_name" in config else None
    if args.run_name is not None:
        validate_experiment_name(args.run_name)
    version = args.run_name if args.run_name is not None else experiment
    if version is None:
        version = config["paths"].get("run_version", "") if args.resume else ""
    if experiment is not None and args.resume and "run_version" in config["paths"]:
        if version != config["paths"]["run_version"]:
            raise ValueError("experiment_name/--run-name differs from the saved resume run; use its saved config")
    explicit = Path(args.resume) if isinstance(args.resume, str) else None
    if explicit is not None:
        explicit = local_path(explicit)
        if args.checkpoint_dir and checkpoints != explicit.parent:
            raise ValueError("--checkpoint-dir differs from the explicit resume checkpoint directory")
        checkpoints = explicit.parent
        inferred = explicit.stem[5:] if explicit.stem.startswith("last-") else ""
        saved_version = str(config["paths"].get("run_version", inferred))
        if (args.run_name is not None or experiment is not None) and version != saved_version:
            raise ValueError("experiment_name/--run-name differs from the resume checkpoint; use its saved config")
        if inferred != saved_version:
            raise ValueError("Resume checkpoint filename differs from the saved run name")
        version = saved_version
    if not isinstance(version, str) or version in {".", ".."} or any(c in version for c in ("/", "\\")):
        raise ValueError("--run-name must be a filename suffix without slashes")

    def occupied(tag):
        weights = ("best.ckpt", "last.ckpt", "config.yaml", "best.yaml")
        return any((checkpoints / versioned_name(n, tag)).exists() for n in weights)

    if args.resume:
        last = explicit or checkpoints / versioned_name("last.ckpt", version)
        if not last.is_file():
            raise FileNotFoundError(f"No last checkpoint to resume: {last}. Use the run's saved config.")
    else:
        if occupied(version):
            if args.run_name is not None or experiment is not None:
                _validate_overwrite_split(config, checkpoints, version)
            else:
                index = 1
                while occupied(f"v{index}"):
                    index += 1
                version = f"v{index}"
        last = checkpoints / versioned_name("last.ckpt", version)
    if args.output_dir:
        output = local_path(args.output_dir)
    elif experiment is not None and (not args.resume or "run_version" not in config["paths"]):
        output = local_path(Path(config["paths"].get("split_output_dir", config["paths"]["output_dir"])) / version)
    else:
        output = local_path(config["paths"]["output_dir"])
    return RunPaths(checkpoints, output, version, last)


def save_run_config(config, paths, *, selected=False):
    config["paths"].update(checkpoint_dir=str(paths.checkpoints), output_dir=str(paths.output),
                            run_version=paths.version)
    if "experiment_name" in config:
        config["experiment_name"] = paths.version
        config["paths"]["experiment_dir"] = str(paths.output)
    config["evaluation"]["checkpoint"] = str(paths.weight("best.ckpt"))
    save_config(config, paths.weight("config.yaml"))
    if selected:
        save_config(config, paths.weight("best.yaml"))


def build_loggers(config, *, run_id=None):
    """Match the original optional W&B logger; no default local training logs."""
    settings = config.get("logging", {}).get("wandb", {})
    if not settings.get("enabled", False) or settings.get("mode") == "disabled":
        return []
    mode = str(settings.get("mode", "online"))
    os.environ["WANDB_MODE"] = mode
    os.environ.pop("WANDB_DISABLED", None)
    directory = local_path(settings.get("save_dir") or config["paths"]["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    loggers = lightning_imports()[2]
    options = {"id": run_id, "resume": "allow"} if run_id else {}
    logger = loggers.WandbLogger(project=str(settings.get("project", "NDP")),
        entity=settings.get("entity") or None, name=str(settings.get("name", "test")),
        save_dir=str(directory), mode=mode, log_model=settings.get("log_model", False),
        tags=settings.get("tags") or None, group=settings.get("group") or None,
        job_type="train", **options)
    logger.log_hyperparams(config)
    return [logger]


def finish_loggers(loggers, status):
    for logger in loggers:
        logger.finalize(status)
        experiment = getattr(logger, "_experiment", None)
        if experiment is not None:
            experiment.finish(exit_code=0 if status == "success" else 1)


@dataclass
class ValidationStopper:
    patience: int | None = 50
    best: float = -float("inf")
    wait: int = 0

    def observe(self, score):
        if score > self.best:
            self.best, self.wait = score, 0
            return True, False
        self.wait += 1
        return False, self.patience is not None and self.wait >= self.patience


class TrainingProgress:
    """Reuse the training line across epochs, like Lightning's default bar."""
    def __init__(self, total, initial=0, enabled=True, stream=None):
        self.total, self.epoch = total, initial
        self.enabled, self.stream = enabled, stream or sys.stderr
        self.bar = None
        self.validation_bar = None
        self.metrics = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._close_validation()
        if self.bar is not None:
            self.bar.close()

    def _close_validation(self):
        if self.validation_bar is not None:
            self.validation_bar.close()
            self.validation_bar = None

    def start_epoch(self, epoch, batches):
        self._close_validation()
        self.epoch = epoch
        description = f"Epoch {epoch}/{self.total} [train]"
        if self.bar is None:
            self.bar = tqdm(total=batches, unit="batch", desc=description,
                            dynamic_ncols=True, disable=not self.enabled, file=self.stream,
                            mininterval=.2, position=0, leave=True)
        else:
            self.bar.set_description(description, refresh=False)
            self.bar.reset(total=batches)

    def training_update(self, batch, loss, step):
        self.metrics.update({"train/loss":f"{loss:.5f}", "step":step})
        self.bar.set_postfix(self.metrics, refresh=False)
        self.bar.update(batch - self.bar.n)

    def validation_update(self, completed, count):
        if self.validation_bar is None:
            self.bar.refresh()
            self.validation_bar = tqdm(total=count, unit="task",
                desc=f"Epoch {self.epoch}/{self.total} [val]", dynamic_ncols=True,
                disable=not self.enabled, file=self.stream, mininterval=.2, position=1, leave=False)
        self.validation_bar.update(completed - self.validation_bar.n)

    def finish_epoch(self, loss, step, score=None, best=None):
        self.metrics.update({"train/loss":f"{loss:.5f}", "step":step})
        if score is not None:
            self.metrics.update({"val/r2":f"{score:.5f}", "best":f"{best:.5f}"})
        self._close_validation()
        self.bar.set_postfix(self.metrics)


# Epoch traversal and optimizer updates.
def epoch_batch_count(tasks, *, random_split, task_batch_size, max_target_points):
    """Count optimizer updates without consuming the training random state."""
    episodes = math.ceil(len(tasks[0]["y"]) / max_target_points) if random_split else len(tasks)
    return math.ceil(episodes / task_batch_size)


def epoch_batches(tasks, *, random_split, task_batch_size, max_target_points):
    """Visit each row (random split) or task (OOD split) once, keeping the tail.

    Each item is (task, target_indices). None selects a fresh Context/Target
    episode via training_task_loss; row batches always use empty Context.
    """
    if not tasks or min(task_batch_size, max_target_points) < 1:
        raise ValueError("Require training tasks and positive batch/target sizes")
    if random_split:
        if len(tasks) != 1:
            raise ValueError("A random split must contain one pooled training task")
        task = tasks[0]
        order = torch.randperm(len(task["y"]), device=task["y"].device)
        episodes = ((task, indices) for indices in order.split(max_target_points))
    else:
        episodes = ((tasks[i], None) for i in torch.randperm(len(tasks)).tolist())
    batch = []
    for episode in episodes:
        batch.append(episode)
        if len(batch) == task_batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def train_epoch(model, tasks, optimizer, ema, *, random_split, task_batch_size,
                ema_decay, gradient_clip_val, max_batches=None, on_update=None):
    model.train()
    total_loss, total_weight, updates = 0.0, 0, 0
    batches = epoch_batches(tasks, random_split=random_split,
        task_batch_size=task_batch_size, max_target_points=model.max_targets)
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        weighted_losses, weights = [], []
        for task, indices in batch:
            if indices is None:
                value = model.training_task_loss(task)["loss"]
                weight = 1
            else:
                empty = torch.empty(0, dtype=torch.long, device=model.device)
                value = model.loss_for_indices(task, empty, indices)["loss"]
                weight = len(indices)
            weighted_losses.append(value * weight)
            weights.append(weight)
        weight = sum(weights)
        loss = torch.stack(weighted_losses).sum() / weight
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_val)
        optimizer.step()
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.lerp_(mp, 1 - ema_decay)
        total_loss += float(loss.detach()) * weight
        total_weight += weight
        updates += 1
        if on_update is not None:
            on_update(updates, total_loss / total_weight)
        if max_batches is not None and updates >= max_batches:
            break
    if not updates:
        raise ValueError("The training epoch contains no examples")
    return total_loss / total_weight, updates


# Shared disjoint Context/Target evaluation protocol.
def stable_seed(seed,task_id,repeat):
    return int(hashlib.sha256(f"{seed}:{task_id}:{repeat}".encode()).hexdigest()[:8],16)


def context_count(count,percentage,minimum):
    return context_size(count,percentage,"percentages",minimum)


def model_context_settings(model):
    return getattr(model,"context_type","percentages"), getattr(
        model,"validation_context_num",getattr(model,"validation_context_percentages",[0]))


def move_task_to_device(task,device):
    return {k:({n:v.to(device) for n,v in value.items()} if isinstance(value,dict) else
               value.to(device) if isinstance(value,torch.Tensor) else value)
            for k,value in task.items()}


@torch.no_grad()
def evaluate_task(model,task,levels,*,repeats,num_samples,sampling_steps,eta,seed,
                  sample_batch_size=None,interval_level=.95,variance_floor=1e-4,
                  finetune=False,finetune_steps=None,finetune_lr=None,finetune_prior_strength=None,
                  finetune_objective=None,context_type="percentages"):
    adaptation=finetune_options(dict(finetune=finetune,finetune_steps=finetune_steps,finetune_lr=finetune_lr,
                                   finetune_prior_strength=finetune_prior_strength,
                                   finetune_objective=finetune_objective),model=model)
    if repeats<1 or num_samples<1:raise ValueError("repeats and num_samples must be positive")
    levels=context_levels(context_type,levels)
    if not 0<interval_level<1 or variance_floor<=0:raise ValueError("Invalid interval/variance settings")
    device=task["y"].device
    n=len(task["y"])
    sizes=[context_size(n,p,context_type,model.min_context) for p in levels]
    required=2 if any(levels) else 1
    if n-max(sizes)<required:
        raise ValueError(f"Task {task['task_id']}: context_num={levels} ({context_type}) "
                         f"must leave at least {required} held-out target points out of {n} experiments")
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    rows=[]
    for repeat in range(repeats):
        runseed=stable_seed(seed,task["task_id"],repeat)
        permutation=np.random.default_rng(runseed).permutation(n)
        ti=torch.tensor(permutation[max(sizes):],device=device,dtype=torch.long)
        truth=task["y"][ti,0].cpu().numpy()
        for level,size in zip(levels,sizes):
            ci=torch.tensor(permutation[:size],device=device,dtype=torch.long)
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(runseed+1)
                for gpu in devices:torch.cuda.default_generators[gpu].manual_seed(runseed+1)
                samples=model.sample_task(task,ci,ti,num_samples,sampling_steps=sampling_steps,
                    eta=eta,sample_batch_size=sample_batch_size,**adaptation).float().cpu().numpy().astype(np.float64)
            if not np.isfinite(samples).all():raise FloatingPointError("Nonfinite predictions")
            actual_percentage=100.*size/n
            rows.append({"context_repeat":repeat,"context_type":context_type,"context_num":level,
                "context_percentage":level if context_type=="percentages" else actual_percentage,
                "actual_context_percentage":actual_percentage,"context_size":size,
                "finetune_applied":finetune and size>0,
                "context_indices":ci.cpu(),"target_indices":ti.cpu(),"truth":truth,"samples":samples,
                "sample_boundary_fraction":float(((samples==0)|(samples==1)).mean()),
                **regression_metrics(truth,samples,interval_level,variance_floor)})
    return rows


def evaluate(model, tasks, config, *, split="test", num_samples=None, sampling_steps=None,
             repeats=None, context_num=None, context_type=None, context_percentages=None,
             return_details=False, verbose=False):
    """Return predictions and scores AFTER repeat averaging.

    ``context_num`` describes counts or percentages per task. ``return_details``
    additionally returns per-repeat metrics and the actual observed rows.
    All levels share targets outside the largest observed set in each repeat.
    """
    settings = config["evaluation"]
    num_samples = int(settings.get("num_samples", 32)) if num_samples is None else num_samples
    sampling_steps = int(settings.get("sampling_steps", 20)) if sampling_steps is None else sampling_steps
    repeats = int(settings.get("repeats", 1)) if repeats is None else repeats
    default_type, default_levels = model_context_settings(model)
    if context_percentages is not None:
        if context_num is not None or context_type not in {None,"percentages"}:
            raise ValueError("Use context_num/context_type instead of mixing legacy percentages")
        context_type, context_num = "percentages", context_percentages
    kind = default_type if context_type is None else context_type
    levels = context_levels(kind, default_levels if context_num is None else context_num)
    interval = float(settings.get("interval_level", .95))
    variance_floor = float(settings.get("variance_floor", 1e-4))
    predictions, metrics, contexts, summaries = [], [], [], []
    # Fail before any model adaptation if a requested count does not fit a task.
    required=2 if any(levels) else 1
    for original in tasks:
        if len(original["y"])-max(context_size(len(original["y"]),v,kind,model.min_context) for v in levels)<required:
            raise ValueError(f"Task {original['task_id']}: context_num={levels} ({kind}) "
                             f"must leave at least {required} held-out target points")
    for original in tasks:
        task = move_task_to_device(original, model.device)
        rows = evaluate_task(
            model, task, levels, context_type=kind,
            repeats=repeats, num_samples=num_samples, sampling_steps=sampling_steps, eta=0,
            seed=int(config["seed"]) + 10000,
            sample_batch_size=int(settings.get("sample_batch_size", 8)),
            interval_level=interval, variance_floor=variance_floor,
            **finetune_options(settings, model=model),
        )
        for row in rows:
            info = {
                "task_id": task["task_id"], "task_label": task.get("task_label", task["task_id"]),
                **{key: row[key] for key in ("context_repeat", "context_type", "context_num",
                    "context_percentage", "actual_context_percentage", "context_size")},
            }
            metrics.append({
                **info, "repeat": row["context_repeat"], "finetune_applied": row["finetune_applied"],
                "target_points": len(row["target_indices"]), **{key: row[key] for key in METRICS},
                "sample_boundary_fraction": row["sample_boundary_fraction"],
            })
            for observed in row["context_indices"].tolist():
                contexts.append({
                    **info, "row_id": int(original["row_id"][observed]),
                    "condition": original["condition_labels"][observed],
                    "observed_yield": float(original["y"][observed, 0]),
                })
            if verbose:
                print(f"{task['task_id']} repeat={row['context_repeat']} "
                      f"fine-tune samples={row['context_num']:g} ({kind}; K={row['context_size']}): "
                      f"R2={row['r2']:.4f} MAE={row['mae']:.4f} RMSE={row['rmse']:.4f} "
                      f"boundary={row['sample_boundary_fraction']:.1%}")
        task_predictions, task_summary = aggregate_task_predictions(original, rows, interval, variance_floor)
        predictions.extend(task_predictions)
        summaries.extend(task_summary)
    if not metrics:
        raise ValueError(f"No {split} tasks")
    result = (pd.DataFrame(predictions), pd.DataFrame(summaries))
    if return_details:
        return (*result, pd.DataFrame(metrics), pd.DataFrame(contexts, columns=CONTEXT_COLUMNS))
    return result


def evaluate_yields(model,tasks,config,*,split="test"):
    """Predict every row and combine repeat samples before dataset-wide scoring."""
    settings=config["evaluation"]
    repeats=int(settings.get("repeats",1))
    num_samples=int(settings.get("num_samples",32))
    sampling_steps=int(settings.get("sampling_steps",20))
    batch=int(settings.get("sample_batch_size",8))
    interval=float(settings.get("interval_level",.95))
    floor=float(settings.get("variance_floor",1e-4))
    if min(repeats,num_samples,batch)<1:raise ValueError("Repeat/sample counts must be positive")
    if not 0<interval<1 or floor<=0:raise ValueError("Invalid interval/variance settings")
    predictions=[]
    alpha=(1-interval)/2
    for original in tasks:
        task=move_task_to_device(original,model.device)
        n=len(task["y"])
        if not n:raise ValueError(f"Task {task['task_id']} has no target experiments")
        device=task["y"].device
        devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
        row_ids=task["row_id"].cpu().tolist()
        truth=task["y"][:,0].detach().cpu().numpy()
        points={int(row_id):{"condition":task["condition_labels"][index],
                "truth":float(truth[index]),"samples":[]} for index,row_id in enumerate(row_ids)}
        for repeat in range(repeats):
            if "profile_weight" in task:
                # Match the fixed row order and sampling seed used for role transfer.
                sampling_seed = int(config["seed"]) + repeat
                targets = torch.arange(n, device=device)
            else:
                runseed=stable_seed(int(config["seed"])+10000,task["task_id"],repeat)
                sampling_seed = runseed + 1
                targets=torch.tensor(np.random.default_rng(runseed).permutation(n),device=device,dtype=torch.long)
            with torch.no_grad(),torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(sampling_seed)
                for gpu in devices:torch.cuda.default_generators[gpu].manual_seed(sampling_seed)
                samples=model.predict_yield(task,targets,num_samples,sampling_steps=sampling_steps,
                    eta=0,sample_batch_size=batch).double().cpu().numpy()
            if not np.isfinite(samples).all():raise FloatingPointError("Nonfinite predictions")
            for column,index in enumerate(targets.tolist()):
                points[int(row_ids[index])]["samples"].append(samples[:,column])
        for row_id,point in sorted(points.items()):
            samples=np.concatenate(point["samples"])
            lower,upper=np.quantile(samples,[alpha,1-alpha])
            predictions.append({"row_id":row_id,"condition":point["condition"],"true_yield":point["truth"],
                "n_repeats":len(point["samples"]),"prediction_mean":float(samples.mean()),
                "prediction_std":float(samples.std()),"lower":float(lower),"upper":float(upper),
                "sample_boundary_fraction":float(((samples==0)|(samples==1)).mean())})
    if not predictions:raise ValueError(f"No {split} tasks")
    return pd.DataFrame(predictions)


def prediction_metadata(config,data,model,args,task_name,checkpoint):
    """Record common model, sampling and prepared-split provenance."""
    settings=config["evaluation"]
    checkpoint_digest=hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            checkpoint_digest.update(chunk)
    split_info=data.summary()
    return {
        "task":task_name,"mode":model.mode,"split":args.split,"checkpoint":str(checkpoint),
        "checkpoint_sha256":checkpoint_digest.hexdigest(),"config":config,
        "repeats":int(settings.get("repeats",1)),"num_samples":int(settings.get("num_samples",32)),
        "sampling_steps":int(settings.get("sampling_steps",20)),"eta":0,
        "sample_batch_size":int(settings.get("sample_batch_size",8)),
        "sampling_seed":int(config["seed"]) + (0 if hasattr(data, "profiles") else 10000),
        "matmul_precision":torch.get_float32_matmul_precision(),"yield_units":"fraction",
        "interval_level":float(settings.get("interval_level",.95)),
        "variance_floor":float(settings.get("variance_floor",1e-4)),
        "prediction_type":model.diffusion.prediction_type,
        "data_split":{key:split_info[key] for key in (
            "validation_source","validation_sampling_unit","train_validation_overlap_rows",
            "train_test_overlap_rows","validation_test_overlap_rows")},
    }


def validation(model,tasks,config,on_task=None):
    """Pool all validation rows per Context level before computing R2.

    By default, pool repeats per experimental row first, matching standalone
    evaluation. Legacy ``metrics`` mode pools tasks within each repeat before
    averaging repeat scores. Multiple Context levels receive equal weight.
    """
    settings=config["evaluation"]
    aggregation=config["training"].get("validation_aggregation","predictions")
    kind, levels=model_context_settings(model)
    pooled={}
    with torch.no_grad():
        if on_task is not None:on_task(0,len(tasks))
        for index,task in enumerate(tasks,1):
            task=move_task_to_device(task,model.device)
            rows=evaluate_task(model,task,levels,context_type=kind,
                repeats=int(config["training"].get("validation_draws",1)),
                num_samples=int(config["training"].get("validation_samples",8)),
                sampling_steps=int(settings.get("sampling_steps",20)),eta=0,
                seed=model.validation_seed,sample_batch_size=8,**finetune_options(settings,model=model))
            if aggregation == "predictions":
                predictions, _ = aggregate_task_predictions(task, rows,
                    float(settings.get("interval_level", .95)), float(settings.get("variance_floor", 1e-4)))
                for row in predictions:
                    truth, means = pooled.setdefault((row["context_num"], None), ([], []))
                    truth.append(row["true_yield"])
                    means.append(row["prediction_mean"])
            else:
                for row in rows:
                    truth, means = pooled.setdefault((row["context_num"], row["context_repeat"]), ([], []))
                    truth.extend(row["truth"])
                    means.extend(row["samples"].mean(axis=0))
            if on_task is not None:on_task(index,len(tasks))
    return float(np.mean([point_regression_metrics(truth, means)["r2"] for truth, means in pooled.values()]))
