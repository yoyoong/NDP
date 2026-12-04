"""Evaluate yield prediction on held-out tasks using observed Context experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Saved training config for an OOD split")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", help="Exact report directory; default: the run output directory")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--repeats", type=int, help="Context draws to combine before computing metrics")
    parser.add_argument("--context-percentages", type=float, nargs="+",
                        help="Context percentages; default: the checkpoint's validation Context levels")
    parser.add_argument("--finetune", action=argparse.BooleanOptionalAction, default=False,
                        help="Adapt a temporary yield head using observed Context only; "
                             "disabled unless explicitly enabled, regardless of the saved config")
    parser.add_argument("--finetune-steps", type=int)
    parser.add_argument("--finetune-lr", type=float)
    parser.add_argument("--finetune-prior-strength", type=float)
    parser.add_argument("--finetune-objective", choices=["trajectory", "prediction", "denoising"])
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("evaluation", "configs/ndp_yield_ood.yaml", argv=argv)
    from src.workflow import run_yield_prediction
    return run_yield_prediction(args, fewshot=True)


if __name__ == "__main__":
    main()
