"""Predict yields on random or OOD splits; pool all test rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Saved training config for a random or OOD split")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", help="Exact report directory; default: <run output>/general_yield_prediction/<split>")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--repeats", type=int, help="Sampling repeats to combine before computing metrics")
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    from src.util.bootstrap import configure_cuda_from_cli
    configure_cuda_from_cli("evaluation", "configs/yield_predict.yaml", argv=argv)
    return run_prediction(args)


def run_prediction(args):
    import torch
    from src.workflow import load_run, evaluate_yields, prediction_config, prediction_metadata
    from src.metrics.reporting import make_general_yield_plots, write_general_yield_tables
    from src.util.artifacts import local_path
    from src.util.utils import seed_everything, save_json

    torch.set_num_threads(4)
    device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    config,data,model=load_run(args.config,args.checkpoint,device,prediction_only=True)
    settings=config["evaluation"]
    for key in ("repeats","num_samples","sampling_steps"):
        value=getattr(args,key,None)
        if value is not None:settings[key]=value
    checkpoint=Path(args.checkpoint or settings["checkpoint"]).expanduser().resolve()
    task_name="general_yield_prediction"
    metadata=prediction_metadata(prediction_config(config),data,model,args,task_name,checkpoint)
    print(f"Task={task_name}; checkpoint={checkpoint}; device={device}",flush=True)
    print(f"repeats={settings.get('repeats',1)}; num_samples={settings.get('num_samples',32)}; "
          f"sampling_steps={settings.get('sampling_steps',20)}",flush=True)
    seed_everything(int(config["seed"]))
    predictions=evaluate_yields(model,data.tasks[args.split],config,split=args.split)
    output=local_path(args.output_dir or Path(config["paths"]["output_dir"])/task_name/args.split)
    summary=write_general_yield_tables(predictions,output,
        variance_floor=float(settings.get("variance_floor",1e-4)))
    metadata.update(aggregation="Pool predictive samples per experimental row across repeats before scoring.",
        uncertainty_aggregation="Empirical mixture of predictive samples across repeats.",
        summary_aggregation="All evaluated rows.",fixed_targets="All evaluated rows in every repeat.")
    save_json(metadata,output/"evaluation_metadata.json")
    make_general_yield_plots(predictions,summary,output)
    print(summary.to_string(index=False),flush=True)
    print(f"Saved {task_name} results to {output}",flush=True)
    return output


if __name__ == "__main__":
    main()
