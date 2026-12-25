"""Train a direct-y or mixed joint diffusion process; no residual stages."""
from __future__ import annotations
import argparse
from shlex import quote
from src.util.bootstrap import configure_cuda_from_cli
configure_cuda_from_cli("training", "configs/yield_predict.yaml")
import torch
import numpy as np
from copy import deepcopy
from src.util.utils import seed_everything, save_json
from src.workflow import (
    configuration, prepare, build_model, move_task_to_device,
    train_epoch, epoch_batch_count, validation,
    TrainingProgress, ValidationStopper, run_paths, save_run_config,
    build_loggers, finish_loggers,
)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/yield_predict.yaml")
    p.add_argument("--data-dir",help="Prepared split directory, e.g. data/buchwald_hartwig_ahneman/Random_split_70_30/Random2")
    p.add_argument("--representation",choices=["rxnfp","drfp","role_aware_morgan"],
        help="Override data.representation from the config")
    p.add_argument("--mode",choices=["yield","joint"])
    p.add_argument("--max-epochs","--epochs",dest="max_epochs",type=int,
        help="Total training epochs, including completed epochs when resuming")
    p.add_argument("--run-name",default=None,help="Override experiment_name, or set the checkpoint suffix for legacy configs")
    p.add_argument("--checkpoint-dir")
    p.add_argument("--output-dir")
    p.add_argument("--resume",nargs="?",const=True,
        help="Resume with the saved config; optionally supply an existing last checkpoint path")
    p.add_argument("--init-checkpoint",help="Initialize a fresh run from direct/joint model weights")
    p.add_argument("--gpu")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--fast-dev-run",action="store_true")
    p.add_argument("--no-wandb",action="store_true")
    args=p.parse_args()
    if args.resume and args.init_checkpoint:raise ValueError("Use --resume or --init-checkpoint, not both")
    c=configuration(args.config,args.mode,for_training=True,
        data_dir=args.data_dir,representation=args.representation)
    train_split(c,args)


def train_split(c,args):
    from src.data.splits import split_identity
    role_transfer = c["data"].get("representation") == "role_transfer"
    if role_transfer and (args.max_epochs is not None or args.resume or args.init_checkpoint):
        raise ValueError("role_transfer trains from scratch for training.steps, without epoch overrides")
    if role_transfer and args.fast_dev_run:
        c["training"]["steps"] = 2
    if args.max_epochs is not None:
        if args.max_epochs<1:raise ValueError("--max-epochs must be positive")
        c["training"]["max_epochs"]=args.max_epochs
    if args.no_wandb:c.setdefault("logging",{}).setdefault("wandb",{})["enabled"]=False
    if args.fast_dev_run:c.setdefault("logging",{}).setdefault("wandb",{})["enabled"]=False
    c["training"].setdefault("validation_seed",int(c["seed"]))
    seed_everything(int(c["training"].get("seed", c["seed"])))
    torch.set_float32_matmul_precision("highest" if role_transfer else "high")
    torch.set_num_threads(int(c["training"].get("cpu_threads",4)))
    device=torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    data=prepare(c)
    has_validation=bool(data.tasks["val"])
    paths=run_paths(c,args)
    model=build_model(c,data).to(device)
    if role_transfer:
        source = "grouped_inner_cv" if data.selection["scores"] else "fixed_parameters"
        print(f"{source}: {data.selection['selected']}", flush=True)
        save_json(data.selection, paths.artifact("selection.json"))
        model.fit_yield_steps(move_task_to_device(data.tasks["train"][0], device))
        save_run_config(c, paths, selected=True)
        model.save_checkpoint(paths.weight("best.ckpt"), step=model.training_cfg["steps"],
                              config=c, split_identity=split_identity(c), validation_source=source)
        save_json(data.summary(), paths.artifact("data_summary.json"))
        print(f"Final role-transfer checkpoint: {paths.weight('best.ckpt')}")
        print(f"Evaluate: python -m src.general_yield_prediction --config {quote(str(paths.weight('config.yaml')))}")
        return {"split_id": c["data"]["split_id"], "seed": int(c["seed"]),
                "data_dir": c["data"]["data_dir"], "config": str(paths.weight("config.yaml")),
                "checkpoint": str(paths.weight("best.ckpt"))}
    if args.init_checkpoint:
        source=type(model).load_from_checkpoint(args.init_checkpoint)
        for key in ["model_cfg","vocab_sizes","categorical_names","continuous_dim","rxnfp_dim","preprocessing"]:
            if source.hparams[key]!=model.hparams[key]:raise ValueError(f"Initialization requires identical {key}")
        old_diffusion={k:v for k,v in source.hparams["diffusion_cfg"].items() if k!="mode"}
        new_diffusion={k:v for k,v in model.hparams["diffusion_cfg"].items() if k!="mode"}
        if old_diffusion!=new_diffusion:raise ValueError("Initialization requires the same diffusion parameterization/schedule")
        model.load_state_dict(source.state_dict())
    train_tasks=[move_task_to_device(t,device) for t in data.tasks["train"]]
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(c["training"].get("lr",1e-3)),
        weight_decay=float(c["training"].get("weight_decay",1e-4)))
    ema=deepcopy(model).eval().requires_grad_(False)
    decay=float(c["training"].get("ema_decay",0.995))
    if not 0<=decay<1:raise ValueError("ema_decay must be in [0,1)")
    paths.checkpoints.mkdir(parents=True,exist_ok=True)
    paths.output.mkdir(parents=True,exist_ok=True)
    start_epoch,step=0,0
    stopper=ValidationStopper(c["training"].get("patience",50))
    validation_score_definition = {
        "tasks": "pooled_rows", "contexts": "equal_weight_r2",
        "repeats": c["training"].get("validation_aggregation", "predictions"),
    }
    payload={}
    if args.resume:
        payload=torch.load(paths.last,map_location=device,weights_only=False)
        if payload.get("split_identity") is not None and payload["split_identity"]!=split_identity(c):
            raise ValueError("Resume checkpoint was trained on a different data.data_dir")
        source=type(model).load_from_checkpoint(paths.last)
        for key in ["model_cfg","diffusion_cfg","vocab_sizes","categorical_names","continuous_dim","rxnfp_dim","preprocessing","context_ratios","min_context"]:
            if source.hparams[key]!=model.hparams[key]:
                raise ValueError(f"Resume requires identical {key}")
        model.load_state_dict(payload["state_dict"])
        ema.load_state_dict(payload.get("ema_state_dict",payload["state_dict"]))
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch=int(payload.get("epoch",0))
        step=int(payload["step"])
        if payload.get("validation_score_definition") == validation_score_definition:
            if payload.get("best_validation_r2") is not None:
                stopper.best=float(payload["best_validation_r2"])
            stopper.wait=int(payload.get("early_stopping_wait",0))
        elif has_validation:
            print("Validation aggregation changed: reset the previous best R2 and early-stopping wait; "
                  "select checkpoints using pooled validation rows from this point.", flush=True)
        if "epoch" not in payload:
            print(f"Legacy step checkpoint: retaining step={step}; epoch count starts at 0.",flush=True)
        if "rng_state" in payload:torch.set_rng_state(payload["rng_state"].cpu())
        if device.type=="cuda" and payload.get("cuda_rng_state") is not None:torch.cuda.set_rng_state(payload["cuda_rng_state"].cpu())
    save_run_config(c,paths)
    save_json(data.summary(),paths.artifact("data_summary.json"))
    save_json(model.preprocessing,paths.artifact("preprocessing.json"))
    total=start_epoch+1 if args.fast_dev_run else c["training"]["max_epochs"]
    every=c["training"]["check_val_every_n_epoch"]
    batch_tasks=int(c["training"].get("task_batch_size",1))
    print(f"Data={c['data']['data_dir']}; representation={c['data']['representation']}",flush=True)
    print(f"Mode={model.mode}; device={device}; train/val/test={data.split_row_counts}; "
          f"epochs={start_epoch}/{total}",flush=True)
    label = "experiment" if "experiment_name" in c else "version"
    print(f"Checkpoints: {paths.checkpoints}; outputs: {paths.output}; {label}: {paths.version or 'base'}",flush=True)
    loggers=build_loggers(c,run_id=payload.get("wandb_run_id"))
    validation_source=data.summary()["validation_source"]
    print(f"W&B enabled={bool(loggers)}; validation source={validation_source}; "
          f"checkpoint selection={'val/r2' if has_validation else 'last epoch'}",flush=True)
    if has_validation:
        print(f"Validation R2: pooled rows per Context; repeat aggregation={validation_score_definition['repeats']}; "
              "equal-weight mean across Context levels.", flush=True)
    wandb_id=getattr(loggers[0].experiment,"id",None) if loggers else None
    batches=epoch_batch_count(train_tasks,random_split=c["data"]["split_method"]=="random",
        task_batch_size=batch_tasks,max_target_points=model.max_targets)
    if args.fast_dev_run:batches=min(batches,2)
    status="failed"
    stopped=False
    try:
        with TrainingProgress(total,start_epoch,c["training"].get("enable_progress_bar",True)) as progress:
            for epoch in range(start_epoch+1,total+1):
                progress.start_epoch(epoch,batches)
                def on_update(update,running_loss):
                    progress.training_update(update,running_loss,step+update)
                    if (step+update)%c["training"].get("log_every_n_steps",1)==0:
                        for logger in loggers:
                            logger.log_metrics({"train/loss":running_loss,"epoch":epoch,
                                "lr":optimizer.param_groups[0]["lr"]},step=step+update)
                loss,updates=train_epoch(model,train_tasks,optimizer,ema,
                    random_split=c["data"]["split_method"]=="random",task_batch_size=batch_tasks,
                    ema_decay=decay,gradient_clip_val=float(c["training"].get("gradient_clip_val",1)),
                    max_batches=2 if args.fast_dev_run else None,on_update=on_update)
                step+=updates
                score=None
                if epoch%every==0 or epoch==total:
                    ema.eval()
                    improved=True
                    if has_validation:
                        score=validation(ema,data.tasks["val"],c,on_task=progress.validation_update)
                        if not np.isfinite(score):raise FloatingPointError("Nonfinite validation score")
                        improved,stopped=stopper.observe(score)
                        for logger in loggers:logger.log_metrics({"val/r2":score,"epoch":epoch},step=step)
                    if improved:
                        ema.save_checkpoint(paths.weight("best.ckpt"),epoch=epoch,step=step,
                            best_validation_r2=stopper.best if has_validation else None,
                            validation_source=validation_source,validation_score_definition=validation_score_definition,
                            config=c,split_identity=split_identity(c))
                        save_run_config(c,paths,selected=True)
                    model.save_checkpoint(paths.last,epoch=epoch,step=step,
                        best_validation_r2=stopper.best if has_validation else None,validation_source=validation_source,
                        validation_score_definition=validation_score_definition,
                        early_stopping_wait=stopper.wait,wandb_run_id=wandb_id,
                        optimizer=optimizer.state_dict(),ema_state_dict=ema.state_dict(),config=c,split_identity=split_identity(c),
                        rng_state=torch.get_rng_state(),
                        cuda_rng_state=torch.cuda.get_rng_state() if device.type=="cuda" else None)
                progress.finish_epoch(loss,step,score,stopper.best)
                if stopped:break
        status="success"
    finally:
        finish_loggers(loggers,status)
    if stopped:print(f"Early stopping: val/r2 did not improve for {stopper.wait} validation checks.",flush=True)
    selection=f"val/r2={stopper.best:.6f}" if has_validation else "last epoch (no validation rows)"
    print(f"Best checkpoint: {paths.weight('best.ckpt')}; {selection}",flush=True)
    print(f"Last checkpoint: {paths.last}",flush=True)
    print(f"Evaluate: python -m src.general_yield_prediction --config {quote(str(paths.weight('config.yaml')))}",flush=True)
    if any(value>0 for value in c["data"]["context_num"]):
        levels=" ".join(f"{value:g}" for value in c["data"]["context_num"] if value>0)
        print(f"Fine-tune: python -m src.finetune_yield_prediction --config {quote(str(paths.weight('config.yaml')))} "
              f"--context-type {c['data']['context_type']} --context-num {levels}",flush=True)
    return {"split_id":c["data"]["split_id"],"seed":int(c["seed"]),
            "data_dir":c["data"]["data_dir"],
            "config":str(paths.weight("config.yaml")),"checkpoint":str(paths.weight("best.ckpt"))}


if __name__ == "__main__":
    main()
