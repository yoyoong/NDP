"""Evaluate yield after temporary fine-tuning with positive observed sample sizes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Saved training config matching the checkpoint and split")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", help="Exact report directory; default: <run output>/finetune_yield_prediction/<split>")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--repeats", type=int, help="Context draws to combine before computing metrics")
    parser.add_argument("--context-type", choices=["count", "percentages"],
                        help="Interpret context_num as experiments per task or percentages")
    parser.add_argument("--context-num", type=float, nargs="+",
                        help="Positive fine-tune sample levels; default: data.context_num")
    parser.add_argument("--finetune-steps", type=int)
    parser.add_argument("--finetune-lr", type=float)
    parser.add_argument("--finetune-prior-strength", type=float)
    parser.add_argument("--finetune-objective", choices=["trajectory", "prediction", "denoising"])
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("evaluation", "configs/yield_predict_finetune.yaml", argv=argv)
    from src.workflow import run_yield_prediction
    return run_yield_prediction(args, finetune=True)


if __name__ == "__main__":
    main()
