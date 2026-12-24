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
    return run_prediction(args)


def run_prediction(args):
    import torch
    from src.data.context import configured_context, context_levels
    from src.models.adaptation import finetune_options
    from src.workflow import configuration, load_run, evaluate, prediction_metadata
    from src.metrics.reporting import make_finetune_yield_plots, write_finetune_yield_tables
    from src.util.artifacts import local_path
    from src.util.utils import seed_everything, save_json

    config=configuration(args.config)
    kind,levels=configured_context(config)
    kind=args.context_type or kind
    levels=context_levels(kind,levels if args.context_num is None else args.context_num,positive=True)
    torch.set_num_threads(4)
    device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    config,data,model=load_run(args.config,args.checkpoint,device)
    settings=config["evaluation"]
    for key in ("repeats","num_samples","sampling_steps","finetune_steps","finetune_lr",
                "finetune_prior_strength","finetune_objective"):
        value=getattr(args,key,None)
        if value is not None:settings[key]=value
    settings["finetune"]=True
    adaptation=finetune_options(settings,model=model)
    checkpoint=Path(args.checkpoint or settings["checkpoint"]).expanduser().resolve()
    task_name="finetune_yield_prediction"
    metadata=prediction_metadata(config,data,model,args,task_name,checkpoint)
    print(f"Task={task_name}; checkpoint={checkpoint}; device={device}",flush=True)
    print(f"context_type={kind}; context_num={levels}; repeats={settings.get('repeats',1)}; finetune=True",flush=True)
    seed_everything(int(config["seed"]))
    predictions,by_task,_,contexts=evaluate(model,data.tasks[args.split],config,split=args.split,
        context_num=levels,context_type=kind,return_details=True)
    output=local_path(args.output_dir or Path(config["paths"]["output_dir"])/task_name/args.split)
    summary=write_finetune_yield_tables(predictions,by_task,contexts,output,
        variance_floor=float(settings.get("variance_floor",1e-4)))
    metadata.update(context_type=kind,context_num=levels,context_seed=int(config["seed"])+10000,
        context_adaptation=adaptation,context_unit="Experiments per reaction task",
        aggregation="Pool predictive samples from available repeats per task/context/row_id before scoring.",
        uncertainty_aggregation="Empirical mixture of predictive samples, including between-Context variation.",
        summary_aggregation="All evaluated rows pooled per fine-tune sample level after repeat pooling.",
        fixed_targets="Across fine-tune sample levels within each repeat; may differ across repeats.")
    save_json(metadata,output/"evaluation_metadata.json")
    make_finetune_yield_plots(predictions,by_task,output)
    print(summary.to_string(index=False),flush=True)
    print(f"Saved {task_name} results to {output}",flush=True)
    return output


if __name__ == "__main__":
    main()
