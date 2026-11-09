from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from shlex import quote
from typing import Any, Dict

from src.bootstrap import configure_cuda_from_cli

CUDA_VISIBLE_DEVICES = configure_cuda_from_cli("training")

import torch
import yaml

from src.data import ReactionTaskDataModule, context_percentages, resolve_dataset_config
from src.artifacts import EVALUATION_NAMES, training_names, versioned_name
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports, load_config

pl, _, _ = lightning_imports()


class FlatCSVLogger(pl.loggers.Logger):
    """Write the local training curve directly into the output directory."""
    def __init__(self, directory: Path, version: str):
        super().__init__()
        self.directory, self.tag = directory, version
        self.path = directory / versioned_name("training_curves.csv", version)
        self.pending, self.fields = [], []
        if self.path.exists():
            with self.path.open(newline="") as handle:
                self.fields = next(csv.reader(handle), [])

    @property
    def name(self):
        return "rdnp"

    @property
    def version(self):
        return self.tag

    @property
    def save_dir(self):
        return str(self.directory)

    @property
    def log_dir(self):
        return str(self.directory)

    def log_hyperparams(self, params):
        pass  # The versioned config.yaml already records the run settings.

    def log_metrics(self, metrics, step=None):
        self.pending.append({"step": step, **{key: value.item() if isinstance(value, torch.Tensor) else value
                                              for key, value in metrics.items()}})

    def save(self):
        if not self.pending:
            return
        fields = list(dict.fromkeys(self.fields + [key for row in self.pending for key in row]))
        rewrite = fields != self.fields and self.path.exists()
        previous = []
        if rewrite:
            with self.path.open(newline="") as handle:
                previous = list(csv.DictReader(handle))
        self.directory.mkdir(parents=True, exist_ok=True)
        header = rewrite or not self.path.exists()
        with self.path.open("w" if rewrite else "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if header:
                writer.writeheader()
            writer.writerows(previous + self.pending)
        self.fields, self.pending = fields, []

    def finalize(self, status):
        self.save()


def _save_run_config(config: Dict[str, Any], checkpoint_dir: Path, checkpoint: Path | None = None) -> None:
    selected = checkpoint is not None
    version = config["paths"].get("run_version", "")
    checkpoint = checkpoint or checkpoint_dir / versioned_name("best.ckpt", version)
    config["paths"]["checkpoint_dir"] = str(checkpoint_dir.resolve())
    config["evaluation"]["checkpoint"] = str(checkpoint.resolve())
    contents = yaml.safe_dump(config, sort_keys=False)
    (checkpoint_dir / versioned_name("config.yaml", version)).write_text(contents, encoding="utf-8")
    if selected and checkpoint.exists():
        # Each version keeps its own split ratios/seed even when config.yaml is
        # updated by a later run in the same dataset/method/stage directory.
        checkpoint.with_suffix(".yaml").write_text(contents, encoding="utf-8")


def _build_loggers(
    config: Dict[str, Any],
    checkpoint_dir: Path,
    lightning_loggers: Any,
) -> tuple[Any, bool, str]:
    """Local CSV logs, with optional W&B logging."""
    local_logger = FlatCSVLogger(Path(config["paths"]["output_dir"]), config["paths"].get("run_version", ""))
    wandb_cfg = config.get("logging", {}).get("wandb", {})
    if not wandb_cfg.get("enabled", False) or wandb_cfg.get("mode") == "disabled":
        return [local_logger], False, "disabled"
    run_name = str(wandb_cfg.get("name", "test"))
    mode = str(wandb_cfg.get("mode", "online"))
    os.environ["WANDB_MODE"] = mode
    os.environ.pop("WANDB_DISABLED", None)
    wandb_dir = Path(wandb_cfg.get("save_dir") or config["paths"]["output_dir"])
    wandb_dir.mkdir(parents=True, exist_ok=True)

    wandb_logger = lightning_loggers.WandbLogger(
        project=str(wandb_cfg.get("project", "test")),
        entity=wandb_cfg.get("entity") or None,
        name=run_name or None,
        save_dir=str(wandb_dir),
        mode=mode,
        log_model=wandb_cfg.get("log_model", False),
        tags=wandb_cfg.get("tags") or None,
        group=wandb_cfg.get("group") or None,
        job_type="train",
        config=config,
    )

    return [local_logger, wandb_logger], True, mode


def _run_paths(config: Dict[str, Any], args: argparse.Namespace) -> tuple[Path, Path, str]:
    """Keep paths flat; distinguish runs with matching filename suffixes."""
    checkpoints = Path(args.checkpoint_dir or config["paths"]["checkpoint_dir"]).expanduser().resolve()
    outputs = Path(args.output_dir or config["paths"]["output_dir"]).expanduser().resolve()
    version = args.run_name or (str(config["paths"].get("run_version", "")) if args.resume else "")
    if version in {".", ".."} or any(c in version for c in ("/", "\\")):
        raise ValueError("--run-name must be a filename suffix without slashes")

    def occupied(tag: str) -> bool:
        names = training_names(tag)
        weights = [names["best.ckpt"], names["last.ckpt"], versioned_name("config.yaml", tag),
                   versioned_name("best.yaml", tag)]
        logs = [name for key, name in names.items() if not key.endswith(".ckpt")]
        return any((checkpoints / name).exists() for name in weights) or any(
            (outputs / name).exists() for name in logs + [versioned_name(n, tag) for n in EVALUATION_NAMES]
        )

    if args.resume:
        names = training_names(version)
        if not (checkpoints / names["last.ckpt"]).is_file():
            raise FileNotFoundError(
                f"No last checkpoint to resume in {checkpoints} and {outputs}, version={version or 'base'}. "
                "Use the saved config.yaml for the intended run. For fresh training, omit --resume "
                "and choose a new --run-name if one was supplied."
            )
    elif occupied(version):
        if args.run_name:
            raise FileExistsError(
                f"Run {args.run_name!r} already exists. Choose another --run-name for fresh training; "
                "use --resume only to continue the same configuration and source code."
            )
        index = 1
        while occupied(f"v{index}"):
            index += 1
        version = f"v{index}"
    return checkpoints, outputs, version


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANP mean + residual epsilon diffusion")
    parser.add_argument("--config", default="configs/rdnp.yaml")
    parser.add_argument("--stage", choices=["mean", "residual", "joint"])
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--init-checkpoint", help="Initialize a new stage from a trained R-DNP checkpoint")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-name", help="Filename suffix, e.g. mean gives best-mean.ckpt")
    parser.add_argument("--resume", action="store_true", help="Resume last.ckpt using the saved config.yaml")
    parser.add_argument("--gpu", help="Physical GPU id(s), e.g. 0")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if args.resume and args.init_checkpoint:
        raise ValueError("Use --resume to continue a run, or --init-checkpoint to start a new stage")

    config = load_config(args.config)
    training = config["training"]
    if args.stage is not None:
        training["stage"] = args.stage
    if args.max_epochs is not None:
        training["max_epochs"] = args.max_epochs
    if args.cpu:
        training.update(accelerator="cpu", devices=1)
    if args.no_wandb:
        config.setdefault("logging", {}).setdefault("wandb", {})["enabled"] = False
    if training.get("stage", "joint") == "residual" and not (args.init_checkpoint or args.resume):
        raise ValueError("--stage residual requires --init-checkpoint from mean/joint training")
    config = resolve_dataset_config(config)
    training = config["training"]
    training.setdefault("validation_seed", int(config["seed"]))
    if not config["data"].get("use_context", True):
        training["validation_context_percentages"] = [0]
    checkpoints, output, version = _run_paths(config, args)
    config["paths"].update(checkpoint_dir=str(checkpoints), output_dir=str(output), run_version=version)
    pl, callbacks, loggers = lightning_imports()
    pl.seed_everything(int(config["seed"]), workers=True)
    torch.set_float32_matmul_precision("high")
    data = ReactionTaskDataModule(config, rebuild_cache=args.rebuild_data)
    data.setup("fit")
    model = NeuralDiffusionProcess(
        model_cfg=config["model"], diffusion_cfg=config["diffusion"], training_cfg=training,
        vocab_sizes=data.vocab_sizes, categorical_names=config["data"]["categorical_conditions"],
        continuous_dim=data.continuous_dim, rxnfp_dim=int(config["rxnfp"]["embedding_dim"]),
        context_ratios=[p / 100 for p in context_percentages(config)],
        min_context=int(config["data"].get("min_context", 1)) if config["data"].get("use_context", True) else 0,
    )
    last_path = checkpoints / versioned_name("last.ckpt", version)
    source_path = str(last_path) if args.resume else args.init_checkpoint
    if source_path:
        source = NeuralDiffusionProcess.load_from_checkpoint(source_path, map_location="cpu")
        for key in ("categorical_names", "vocab_sizes", "continuous_dim", "rxnfp_dim"):
            if source.hparams[key] != model.hparams[key]:
                raise ValueError(f"Checkpoint {key} differs from the requested model/data configuration")
        old_arch, new_arch = dict(source.hparams["model_cfg"]), dict(model.hparams["model_cfg"])
        old_scale, new_scale = old_arch.pop("context_y_scale", 1.0), new_arch.pop("context_y_scale", 1.0)
        if old_arch != new_arch or not torch.equal(source.diffusion.alpha_bars, model.diffusion.alpha_bars):
            raise ValueError("Initialization requires the same network architecture and diffusion schedule")
        if args.resume and source.training_stage != model.training_stage:
            raise ValueError("Resuming requires the same stage; use --init-checkpoint for a new stage")
        changed_head = source.diffusion.prediction_type != model.diffusion.prediction_type
        if args.resume and (changed_head or old_scale != new_scale):
            raise ValueError("--resume cannot change prediction_type or context_y_scale; use --init-checkpoint")
        state = source.state_dict()
        if old_scale != new_scale:
            # Change input units without changing the initialized mean function.
            key = "context_encoder.token_mlp.0.weight"
            state[key] = state[key].clone()
            state[key][:, -1] *= float(old_scale) / float(new_scale)
            print(f"Context input scale: {old_scale} -> {new_scale}; preserved the initialized mean")
        if changed_head:
            # Identical tensor shapes do not imply identical epsilon/v semantics.
            state.update({key: value for key, value in model.state_dict().items() if key.startswith("denoiser.")})
            print("Diffusion parameterization changed: transferred the mean and reset the denoiser")
        model.load_state_dict(state, strict=True)
        del source

    checkpoints.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    _save_run_config(config, checkpoints)
    max_epochs = int(training.get("max_epochs", 500))
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    every = min(max_epochs, int(training.get("check_val_every_n_epoch", 5)))
    if every < 1:
        raise ValueError("check_val_every_n_epoch must be positive")
    checkpoint = callbacks.ModelCheckpoint(
        dirpath=checkpoints, filename=Path(versioned_name("best.ckpt", version)).stem,
        monitor="val/r2", mode="max", save_top_k=1, save_last=True,
    )
    checkpoint.CHECKPOINT_NAME_LAST = last_path.stem
    logger, wandb_enabled, _ = _build_loggers(config, checkpoints, loggers)
    trainer = pl.Trainer(
        default_root_dir=str(checkpoints), accelerator=training.get("accelerator", "auto"),
        devices=training.get("devices", 1), precision=training.get("precision", "32-true"),
        max_epochs=max_epochs, check_val_every_n_epoch=every,
        gradient_clip_val=float(training.get("gradient_clip_val", 1.0)),
        log_every_n_steps=int(training.get("log_every_n_steps", 1)),
        callbacks=[checkpoint, callbacks.LearningRateMonitor(logging_interval="epoch"),
                   callbacks.EarlyStopping(monitor="val/r2", mode="max", patience=int(training.get("patience", 50)))],
        logger=logger, fast_dev_run=args.fast_dev_run,
    )
    print(f"CUDA_VISIBLE_DEVICES={CUDA_VISIBLE_DEVICES!r}; W&B enabled={wandb_enabled}")
    print("Data:", data.summary())
    print(f"Stage={model.training_stage}; validation contexts={model.validation_context_percentages}")
    print(f"Diffusion head={model.diffusion.prediction_type}; objective=epsilon MSE; "
          f"context_y_scale={model.context_encoder.y_scale}; task_shift_std={model.task_shift_std}")
    print("Select best by val/r2 (maximize), with equal task/context/repeat weights, including 0%")
    print(f"Checkpoints: {checkpoints}; outputs: {output}; version: {version or 'base'}")
    trainer.fit(model, datamodule=data, ckpt_path=str(last_path) if args.resume else None)
    if not args.fast_dev_run:
        if not checkpoint.best_model_path:
            raise RuntimeError("No checkpoint selected; ensure validation ran and val/r2 was finite")
        # Explicitly save the final state even when the last validation did not improve.
        trainer.save_checkpoint(str(last_path))
        _save_run_config(config, checkpoints, Path(checkpoint.best_model_path))
        names = training_names(version)
        result = {"stage": model.training_stage, "checkpoint": checkpoint.best_model_path,
                  "last_checkpoint": str(last_path), "best_validation_r2": float(checkpoint.best_model_score),
                  "validation_context_percentages": model.validation_context_percentages,
                  "selection": "macro mean over tasks, context levels and repeats, including zero context"}
        (output / names["result.json"]).write_text(json.dumps(result, indent=2))
        print(f"Best checkpoint: {checkpoint.best_model_path}; val/r2={result['best_validation_r2']:.6f}")
        print(f"Last checkpoint: {last_path}")
        print(f"Evaluate: python evaluate.py --config {quote(str(checkpoints / versioned_name('config.yaml', version)))}")


if __name__ == "__main__":
    main()
