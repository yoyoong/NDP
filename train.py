from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict

from src.bootstrap import configure_cuda_from_cli

CUDA_VISIBLE_DEVICES = configure_cuda_from_cli("training")

import torch

from src.data import ReactionTaskDataModule, resolve_dataset_config, uses_pointwise_mode
from src.model import NeuralDiffusionProcess
from src.utils import lightning_imports, load_config, seed_everything


def _build_loggers(
    config: Dict[str, Any],
    checkpoint_dir: Path,
    lightning_loggers: Any,
) -> tuple[Any, bool, str]:
    """Create the local CSV logger and, by default, a W&B logger."""
    local_logger = lightning_loggers.CSVLogger(save_dir=str(checkpoint_dir / "logs"), name="ndp")
    wandb_cfg = config.get("logging").get("wandb")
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
    wandb_run.save("configs/*.yml", base_path=".")

    return [local_logger, wandb_logger], True, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a set-conditioned Neural Diffusion Process")
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--max-epochs", type=int, default=500, help="Optional smoke-test override")
    parser.add_argument("--checkpoint-dir", default=None, help="Optional output-directory override")
    parser.add_argument("--gpu", default=0, help="Physical GPU id(s), e.g. 0 or 0,1")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B and keep only local CSV logs")
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default=None,
        help="Override logging.wandb.mode from the YAML config",
    )
    parser.add_argument("--wandb-name", default=None, help="Optional W&B run-name override")
    args = parser.parse_args()

    config = resolve_dataset_config(load_config(args.config))
    seed = int(config["seed"])
    seed_everything(seed)
    pl, callbacks, loggers = lightning_imports()
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    data = ReactionTaskDataModule(config)
    data.setup("fit")
    pointwise_mode = uses_pointwise_mode(config)
    use_context = bool(config["data"].get("use_context", True))
    if pointwise_mode or not use_context:
        context_percentages = [0.0]
    else:
        context_percentages = [
            float(value) for value in config["data"]["context_percentages"]
        ]
        if not context_percentages or any(
            value < 0.0 or value >= 100.0 for value in context_percentages
        ):
            raise ValueError("data.context_percentages must contain values in [0, 100)")
    model = NeuralDiffusionProcess(
        model_cfg=config["model"],
        diffusion_cfg=config["diffusion"],
        training_cfg=config["training"],
        vocab_sizes=data.vocab_sizes,
        categorical_names=config["data"]["categorical_conditions"],
        continuous_dim=data.continuous_dim,
        rxnfp_dim=int(config["rxnfp"]["embedding_dim"]),
        context_ratios=[value / 100.0 for value in context_percentages],
        min_context=int(config["data"]["min_context"]) if use_context else 0,
        include_context_in_target=bool(config["data"].get("include_context_in_target", True)),
        pointwise_mode=pointwise_mode,
    )

    checkpoint_dir = Path(args.checkpoint_dir or config["paths"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, checkpoint_dir / "config.yaml")
    checkpoint = callbacks.ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=config.get("logging").get("wandb").get("name", "best"),
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stop = callbacks.EarlyStopping(
        monitor="val/loss", mode="min", patience=int(config["training"]["patience"])
    )
    learning_rate = callbacks.LearningRateMonitor(logging_interval="epoch")
    logger, wandb_enabled, wandb_mode = _build_loggers(config, checkpoint_dir, loggers)
    trainer = pl.Trainer(
        accelerator=config["training"].get("accelerator", "auto"),
        devices=config["training"].get("devices", 1),
        precision=config["training"].get("precision", "32-true"),
        max_epochs=args.max_epochs or int(config["training"]["max_epochs"]),
        gradient_clip_val=float(config["training"].get("gradient_clip_val", 0.0)),
        log_every_n_steps=int(config["training"].get("log_every_n_steps", 1)),
        callbacks=[checkpoint, early_stop, learning_rate],
        logger=logger,
        fast_dev_run=args.fast_dev_run,
    )
    print(f"CUDA_VISIBLE_DEVICES={CUDA_VISIBLE_DEVICES!r}")
    print(f"W&B logging: {'enabled' if wandb_enabled else 'disabled'} (mode={wandb_mode})")
    print("Data summary:", data.summary())
    print(f"Trainable parameters: {sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad):,}")
    trainer.fit(model, datamodule=data)
    if not args.fast_dev_run:
        print(f"Best checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
