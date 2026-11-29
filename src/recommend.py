"""Generate reaction conditions, optionally conditioned on a desired yield."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.util.bootstrap import configure_cuda_from_cli
configure_cuda_from_cli("evaluation","configs/ndp_joint.yaml")
import torch
import pandas as pd
from src.workflow import load_run,local_path
from src.workflow import move_task_to_device
from src.util.utils import seed_everything,save_json
from src.models.adaptation import adapt_yield_head,finetune_options


@torch.no_grad()
def generate_candidates(model,task,context_indices,core_index=0,*,count=256,target_y=.9,
                        fixed_conditions=None,sampling_steps=20,score_samples=16,
                        finetune=False,finetune_steps=None,finetune_lr=None,finetune_prior_strength=None,
                        finetune_objective=None):
    options=finetune_options(dict(finetune=finetune,finetune_steps=finetune_steps,finetune_lr=finetune_lr,
                                 finetune_prior_strength=finetune_prior_strength,
                                 finetune_objective=finetune_objective),model=model)
    if options["finetune"] and len(context_indices):
        model=adapt_yield_head(model,task,context_indices,steps=options["finetune_steps"],lr=options["finetune_lr"],
                              prior_strength=options["finetune_prior_strength"],objective=options["finetune_objective"],
                              sampling_steps=sampling_steps)
    generated=model.generate_task(task,context_indices,core_index,num_samples=count,target_y=target_y,
        fixed_conditions=fixed_conditions,sampling_steps=sampling_steps)
    continuous=generated["continuous"][:,0]
    cats={n:v[:,0] for n,v in generated["categorical"].items()}
    # Score generated x by a fresh forward query. A clamped target yield is
    # a request, not a prediction and not evidence the condition attains it.
    core=task["rxnfp"]
    core=core if core.ndim==1 else core[core_index]
    numeric=torch.cat([continuous,continuous.new_zeros((count,1))],-1).unsqueeze(0)
    nm,cm=model.masks(numeric,"forward")
    scores=model.sample(core.reshape(1,1,-1).expand(1,count,-1),num_samples=score_samples,
        known_numeric=numeric,numeric_mask=nm,known_categorical={n:v.unsqueeze(0) for n,v in cats.items()},
        categorical_mask=cm,context=model.context(task,context_indices),sampling_steps=sampling_steps)["y"]
    pp=model.preprocessing or {}
    inverse={n:{int(v):k for k,v in voc.items()} for n,voc in pp.get("vocabs",{}).items()}
    rows=[]
    reaction_core=(task["reaction_cores"][core_index] if "reaction_cores" in task else task.get("reaction_core"))
    reaction_id=(task["reaction_ids"][core_index] if "reaction_ids" in task else task.get("task_id"))
    for i in range(count):
        row={n:inverse.get(n,{}).get(int(v[i]),str(int(v[i]))) for n,v in cats.items()}
        feasible=True
        for j,n in enumerate(pp.get("continuous_columns",[])):
            stats=pp["continuous_stats"][n]
            value=float(continuous[i,j])*stats["std"]+stats["mean"]
            row[n]=value
            feasible &= stats["min"]-1e-6<=value<=stats["max"]+1e-6
        row.update(requested_yield=target_y,predicted_yield=float(scores[:,i].mean()),
                   predicted_std=float(scores[:,i].std(unbiased=False)),within_training_bounds=bool(feasible))
        row.update(reaction_id=reaction_id,reaction_core=reaction_core)
        if target_y is None:row["joint_sampled_yield"]=float(generated["y"][i,0])
        rows.append(row)
    frame=pd.DataFrame(rows)
    fields=[*model.names,*pp.get("continuous_columns",[])]
    if fields:frame=frame.drop_duplicates(fields)
    return frame.sort_values("predicted_yield",ascending=False).reset_index(drop=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--split",choices=["train","val","test"],default="test")
    p.add_argument("--task-index",type=int,default=0)
    p.add_argument("--core-row-id",type=int)
    p.add_argument("--context-rows",default="",help="Comma-separated observed source row IDs in the selected task")
    p.add_argument("--target-y",type=float,default=None,help="Yield fraction in [0,1]; omit to jointly generate x,y")
    p.add_argument("--fixed",default="{}",help='JSON, e.g. {"base":"...","temperature":80}')
    p.add_argument("--num-candidates",type=int,default=256)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--output")
    p.add_argument("--finetune",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--finetune-steps",type=int)
    p.add_argument("--finetune-lr",type=float)
    p.add_argument("--finetune-prior-strength",type=float)
    p.add_argument("--finetune-objective",choices=["trajectory","prediction","denoising"])
    p.add_argument("--gpu")
    p.add_argument("--cpu",action="store_true")
    args=p.parse_args()
    if args.top_k<1:raise ValueError("top-k must be positive")
    torch.set_num_threads(4)
    device="cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    c,data,model=load_run(args.config,args.checkpoint,device)
    for key in ["finetune","finetune_steps","finetune_lr","finetune_prior_strength","finetune_objective"]:
        value=getattr(args,key)
        if value is not None:c["evaluation"][key]=value
    if not c["data"].get("use_context",True):c["evaluation"]["finetune"]=False
    adaptation=finetune_options(c["evaluation"],model=model)
    seed_everything(c["seed"])
    task=move_task_to_device(data.tasks[args.split][args.task_index],model.device)
    ids=task["row_id"].tolist()
    index=ids.index(args.core_row_id) if args.core_row_id is not None else 0
    requested=[int(x) for x in args.context_rows.split(",") if x]
    if any(x not in ids for x in requested):raise ValueError("Context rows must belong to the selected task")
    ci=torch.tensor([ids.index(x) for x in requested],device=model.device,dtype=torch.long)
    if len(ci) and c["data"]["split_method"]=="random" and "reaction_ids" in task:
        if any(task["reaction_ids"][i]!=task["reaction_ids"][index] for i in ci.tolist()):
            raise ValueError("Context must describe the fixed query reaction")
    frame=generate_candidates(model,task,ci,index,count=args.num_candidates,target_y=args.target_y,
        fixed_conditions=json.loads(args.fixed),sampling_steps=c["evaluation"]["sampling_steps"],**adaptation)
    feasible=frame[frame.within_training_bounds].head(args.top_k)
    if feasible.empty:raise RuntimeError("No feasible unique conditions generated; increase --num-candidates")
    path=local_path(args.output or Path(c["paths"]["output_dir"])/"recommendations.csv")
    path.parent.mkdir(parents=True,exist_ok=True)
    feasible.to_csv(path,index=False)
    save_json({"core_row_id":ids[index],"context_rows":requested,"target_y":args.target_y,
        "generated":args.num_candidates,"unique":len(frame),"feasible":int(frame.within_training_bounds.sum()),
        "context_adaptation":{**adaptation,"applied":adaptation["finetune"] and len(ci)>0,
                              "scope":f"diffusion_yield_output_{model.denoiser.yield_head_type}"},
        "yield_units":"fraction","predicted_yield":"fresh forward diffusion mean; experimental validation required"},path.with_suffix(".json"))
    print(feasible.to_string(index=False))
    print("Saved:",path)


if __name__=="__main__":main()
