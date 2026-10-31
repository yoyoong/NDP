from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict

from src.bootstrap import configure_cuda_from_cli

CUDA_VISIBLE_DEVICES = configure_cuda_from_cli("training")

import torch
import yaml

from src.data import ReactionTaskDataModule, context_percentages, resolve_dataset_config
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports, load_config


def _save_run_config(config: Dict[str, Any], checkpoint_dir: Path, checkpoint: Path | None = None) -> None:
    selected = checkpoint is not None
    checkpoint = checkpoint or checkpoint_dir / "best.ckpt"
    config["paths"]["checkpoint_dir"] = str(checkpoint_dir.resolve())
    config["evaluation"]["checkpoint"] = str(checkpoint.resolve())
    contents = yaml.safe_dump(config, sort_keys=False)
    (checkpoint_dir / "config.yaml").write_text(contents, encoding="utf-8")
    if selected and checkpoint.exists():
        # Each version keeps its own split ratios/seed even when config.yaml is
        # updated by a later run in the same dataset/method/stage directory.
        checkpoint.with_suffix(".yaml").write_text(contents, encoding="utf-8")


def _build_loggers(
    config: Dict[str, Any],
    checkpoint_dir: Path,
    lightning_loggers: Any,
) -> tuple[Any, bool, str]:
    """Create the local CSV logger and, by default, a W&B logger."""
    local_logger = lightning_loggers.CSVLogger(save_dir=str(checkpoint_dir / "logs"), name="ndp")
    wandb_cfg = config.get("logging", {}).get("wandb", {})
    if not wandb_cfg.get("enabled", True) or wandb_cfg.get("mode") == "disabled":
        return [local_logger], False, "disabled"
    run_name = str(wandb_cfg.get("name", "test"))
    mode = str(wandb_cfg.get("mode", "online"))
    os.environ["WANDB_MODE"] = mode
    os.environ.pop("WANDB_DISABLED", None)
    wandb_dir = Path(wandb_cfg.get("save_dir") or checkpoint_dir)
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
    wandb_run = wandb_logger.experiment
    wandb_run.save("src/**/*.py", base_path=".")
    wandb_run.save("configs/*.yaml", base_path=".")

    return [local_logger, wandb_logger], True, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a conditional Residual Diffusion Neural Process")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs")
    parser.add_argument("--stage", choices=["mean", "residual", "joint"], default=None)
    parser.add_argument("--init-checkpoint", default=None, help="Initialize weights from an R-DNP checkpoint")
    parser.add_argument("--checkpoint-dir", default=None, help="Optional output-directory override")
    parser.add_argument("--gpu", default=None, help="Physical GPU id(s), e.g. 0 or 0,1")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--rebuild-data", action="store_true", help="Recompute RXNFP vectors and rebuild preprocessing caches")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B and keep only local CSV logs")
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default=None,
        help="Override logging.wandb.mode from the YAML config",
    )
    parser.add_argument("--wandb-name", default=None, help="Optional W&B run-name override")
    args = parser.parse_args()

    config = load_config(args.config)
    training = config["training"]
    if args.stage is not None:
        training["stage"] = args.stage
    if args.max_epochs is not None:
        training["max_epochs"] = args.max_epochs
    if args.cpu:
        training["accelerator"] = "cpu"
        training["devices"] = 1
    wandb_cfg = config.setdefault("logging", {}).setdefault("wandb", {})
    if args.no_wandb:
        wandb_cfg["enabled"] = False
    if args.wandb_mode is not None:
        wandb_cfg["mode"] = args.wandb_mode
    if args.wandb_name is not None:
        wandb_cfg["name"] = args.wandb_name
    if training.get("stage", "joint") == "residual" and not args.init_checkpoint:
        raise ValueError("--stage residual requires --init-checkpoint from a trained R-DNP mean/joint stage")
    # Resolve stage-dependent directories after CLI overrides are applied.
    config = resolve_dataset_config(config)
    training = config["training"]
    seed = int(config["seed"])
    pl, callbacks, loggers = lightning_imports()
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    data = ReactionTaskDataModule(config, rebuild_cache=args.rebuild_data)
    data.setup("fit")
    use_context = bool(config["data"].get("use_context", True))
    percentages = context_percentages(config)
    model = NeuralDiffusionProcess(
        model_cfg=config["model"],
        diffusion_cfg=config["diffusion"],
        training_cfg=config["training"],
        vocab_sizes=data.vocab_sizes,
        categorical_names=config["data"]["categorical_conditions"],
        continuous_dim=data.continuous_dim,
        rxnfp_dim=int(config["rxnfp"]["embedding_dim"]),
        context_ratios=[value / 100.0 for value in percentages],
        min_context=int(config["data"]["min_context"]) if use_context else 0,
        include_context_in_target=bool(config["data"].get("include_context_in_target", True)),
    )
    if args.init_checkpoint:
        source = NeuralDiffusionProcess.load_from_checkpoint(args.init_checkpoint, map_location="cpu")
        if (source.mean_predictor.mode != model.mean_predictor.mode or
                source.hparams["model_cfg"].get("mean_target_self_attention", True) !=
                model.hparams["model_cfg"].get("mean_target_self_attention", True)):
            raise ValueError("Mean architecture changed: train the new mean stage first, then initialize "
                             "residual training from its checkpoint. Legacy checkpoints remain evaluable with their original architecture.")
        if source.center_yields != model.center_yields or not torch.equal(
            source.diffusion.alpha_bars, model.diffusion.alpha_bars,
        ):
            raise ValueError("Initialization checkpoint must use the same yield scaling and diffusion schedule")
        source_state = source.state_dict()
        if source.diffusion.prediction_type != model.diffusion.prediction_type or source.residual_scale != model.residual_scale:
            # Epsilon and v heads have different meanings despite identical shapes.
            # Transfer the base predictor and start a fresh residual denoiser.
            for key, value in model.state_dict().items():
                if key.startswith("denoiser."):
                    source_state[key] = value
            print("Prediction type or residual scale changed: initializing base predictor from checkpoint; resetting denoiser")
        model.load_state_dict(source_state, strict=True)
        del source

    checkpoint_dir = Path(args.checkpoint_dir or config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _save_run_config(config, checkpoint_dir)
    monitor = str(training.get("checkpoint_monitor", "auto"))
    if monitor == "auto":
        monitor = ("val/context_mse" if model.validation_context_percentages else "val/mean_loss") if model.training_stage == "mean" else (
            "val/sample_mse" if model.validation_samples > 0 else "val/loss"
        )
    if monitor.startswith("val/sample_") and (model.validation_samples == 0 or model.training_stage == "mean"):
        raise ValueError("Sample-based checkpoint selection requires validation_samples > 0 and a diffusion training stage")
    checkpoint = callbacks.ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best",
        monitor=monitor,
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    learning_rate = callbacks.LearningRateMonitor(logging_interval="epoch")
    logger, wandb_enabled, wandb_mode = _build_loggers(config, checkpoint_dir, loggers)
    trainer = pl.Trainer(
        default_root_dir=str(checkpoint_dir),
        accelerator=config["training"].get("accelerator", "auto"),
        devices=config["training"].get("devices", 1),
        precision=config["training"].get("precision", "32-true"),
        max_epochs=int(config["training"]["max_epochs"]),
        check_val_every_n_epoch=int(config["training"].get("check_val_every_n_epoch", 1)),
        gradient_clip_val=float(config["training"].get("gradient_clip_val", 0.0)),
        log_every_n_steps=int(config["training"].get("log_every_n_steps", 1)),
        callbacks=[checkpoint, learning_rate],
        logger=logger,
        fast_dev_run=args.fast_dev_run,
    )
    print(f"CUDA_VISIBLE_DEVICES={CUDA_VISIBLE_DEVICES!r}")
    print(f"W&B logging: {'enabled' if wandb_enabled else 'disabled'} (mode={wandb_mode})")
    print("Data summary:", data.summary())
    print(f"R-DNP training stage: {model.training_stage}")
    print(f"Mean mode: {model.mean_predictor.mode}; unobserved mean supervision: {model.mean_loss_on_unobserved}")
    print(f"Diffusion prediction type: {model.diffusion.prediction_type}; checkpoint monitor: {monitor}")
    print(f"Checkpoint directory: {checkpoint_dir.resolve()}")
    print(f"Trainable parameters: {sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad):,}")
    trainer.fit(model, datamodule=data)
    if not args.fast_dev_run:
        if not checkpoint.best_model_path:
            raise RuntimeError("No best checkpoint was selected. Ensure validation runs within max_epochs "
                               "and the configured monitor is logged; use --fast-dev-run for a one-batch check.")
        # ModelCheckpoint may choose best-v1.ckpt in an existing directory.
        # Persist the actual selected file so evaluating the saved config cannot
        # silently load an older best.ckpt from a previous run.
        _save_run_config(config, checkpoint_dir, Path(checkpoint.best_model_path))
        print(f"Best checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
