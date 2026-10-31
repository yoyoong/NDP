from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.bootstrap import configure_cuda_from_cli

CUDA_VISIBLE_DEVICES = configure_cuda_from_cli("evaluation")

import torch
from src.data import ReactionTaskDataModule, resolve_dataset_config
from src.model import NeuralDiffusionProcess
from src.metrics import regression_metrics
from src.utils import load_config, resolve_device
from evaluate import move_task_to_device, _stable_seed

parser=argparse.ArgumentParser()
parser.add_argument('--config',default='configs/rdnp.yaml')
parser.add_argument('--checkpoint',required=True)
parser.add_argument('--output-dir',default=None)
parser.add_argument('--splits',nargs='+',default=['val'],choices=['train','val','test'])
parser.add_argument('--repeats',type=int,default=2)
parser.add_argument('--num-samples',type=int,default=16)
parser.add_argument('--sampling-steps',type=int,default=100)
parser.add_argument('--percentages',nargs='+',type=float,default=[0,2.5,5,10,20])
parser.add_argument('--gpu',default=None,help='Physical GPU id(s)')
parser.add_argument('--cpu',action='store_true')
args=parser.parse_args()
torch.set_num_threads(2)
config=resolve_dataset_config(load_config(args.config))
device=resolve_device('cpu' if args.cpu else config['evaluation'].get('device','auto'))
if device.type=='cuda' and device.index is None:
 device=torch.device('cuda',torch.cuda.current_device())
data=ReactionTaskDataModule(config); data.setup()
model=NeuralDiffusionProcess.load_from_checkpoint(args.checkpoint,map_location=device).to(device).eval()
rows=[]; gradients=[]; raw_predictions=[]
percentages=sorted({0.0, *args.percentages})
if not percentages or min(percentages)<0 or max(percentages)>=100: raise ValueError('Context percentages must lie in [0,100)')
if min(args.repeats,args.num_samples,args.sampling_steps)<1: raise ValueError('Counts must be positive')
output=Path(args.output_dir or Path(config['paths']['experiment_dir'])/'diagnostics'/'context'); output.mkdir(parents=True,exist_ok=True)
original_sampler=model.diffusion.sample

def common_noise_sampler(**kwargs):
 # Allocate known-point noise also for a disabled inpainting path, so subsequent
 # stochastic reverse steps use identical random numbers in paired comparisons.
 if kwargs.get('known_y0') is None:
  kwargs['known_y0']=torch.zeros(kwargs['shape'],device=kwargs['device'])
  kwargs['known_mask']=torch.zeros(kwargs['shape'],device=kwargs['device'],dtype=torch.bool)
 return original_sampler(**kwargs)

for split in args.splits:
 for original in data.tasks[split]:
  task=move_task_to_device(original,device)
  n=len(task['y'])
  for repeat in range(args.repeats):
   rng=np.random.default_rng(_stable_seed(int(config['seed']),str(task['task_id']),repeat))
   perm=rng.permutation(n)
   max_count=min(round(n*max(percentages)/100),n-1)
   probe=torch.as_tensor(perm[max_count:],device=device,dtype=torch.long)
   query=torch.arange(n,device=device) if model.include_context_in_target else probe
   positions=probe if model.include_context_in_target else torch.arange(len(probe),device=device)
   truth=task['y'][probe,0].cpu().numpy()
   sample_seed=_stable_seed(int(config['seed'])+123456,str(task['task_id']),repeat)
   baseline=None
   for pct in percentages:
    k=min(round(n*pct/100),n-1)
    context=torch.as_tensor(perm[:k],device=device,dtype=torch.long)
    variants=['normal']
    if pct==max(percentages) and k:
     variants += ['shuffle_y','mean_y','shift_up','shift_down','cross_off','inpaint_off','denoiser_cross_off','shift_up_inpaint_off','shift_down_inpaint_off']
     if model.mean_predictor.mode=='context_residual': variants += ['adapter_off','adapter_global_only']
    reference=None
    for variant in variants:
     changed=dict(task); changed['y']=task['y'].clone()
     if variant=='shuffle_y':
      order=np.random.default_rng(sample_seed+1).permutation(k)
      changed['y'][context]=task['y'][context[torch.as_tensor(order,device=device)]]
     elif variant=='mean_y': changed['y'][context]=task['y'][context].mean()
     elif variant.startswith(('shift_up','shift_down')):
      delta=.2 if variant.startswith('shift_up') else -.2
      changed['y'][context]=(task['y'][context]+delta).clamp(0,1)
     with ExitStack() as stack:
      if variant=='cross_off': stack.enter_context(patch.object(model.context_encoder,'forward',return_value=None))
      if variant=='adapter_off':
       stack.enter_context(patch.object(model.mean_predictor.residual_adapter,'forward',side_effect=lambda xt,xc,errors:torch.zeros_like(xt[...,:1])))
      if variant=='adapter_global_only': stack.enter_context(patch.object(model.mean_predictor.residual_adapter,'local',False))
      if variant.endswith('inpaint_off'): stack.enter_context(patch.object(model,'inpaint_context',False))
      if variant=='denoiser_cross_off':
       denoise_forward=model.denoiser.forward
       stack.enter_context(patch.object(model.denoiser,'forward',side_effect=lambda noisy,xt,ts,ctx,mu:denoise_forward(noisy,xt,ts,None,mu)))
      stack.enter_context(patch.object(model.diffusion,'sample',side_effect=common_noise_sampler))
      with torch.no_grad():
       base=model.predict_task_mean(changed,context,query)[positions].cpu().numpy().astype(np.float64)
       devices=[device.index] if device.type=='cuda' else []
       with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(sample_seed)
        if device.type=='cuda': torch.cuda.default_generators[device.index].manual_seed(sample_seed)
        draws=model.sample_task(changed,context,query,args.num_samples,args.sampling_steps,eta=float(config['diffusion'].get('ddim_eta',.5)))[:,positions].cpu().numpy().astype(np.float64)
     mean=draws.mean(0)
     if variant=='normal': reference=(base,mean)
     if pct==min(percentages) and variant=='normal': baseline=(base,mean)
     metrics=regression_metrics(truth,draws)
     base_metrics=regression_metrics(truth,base[None])
     row={'split':split,'task_id':task['task_id'],'repeat':repeat,'context_percentage':pct,'context_size':k,'target_points':len(probe),'variant':variant,
          'observed_y_mean':float(changed['y'][context].mean()) if k else None,
          **metrics,**{'base_'+key:base_metrics[key] for key in ['mae','rmse','r2']},
          'base_abs_delta_normal':float(np.abs(base-reference[0]).mean()),'generated_abs_delta_normal':float(np.abs(mean-reference[1]).mean()),
          'base_signed_delta_normal':float((base-reference[0]).mean()),'generated_signed_delta_normal':float((mean-reference[1]).mean()),
          'base_abs_delta_k0':float(np.abs(base-baseline[0]).mean()),'generated_abs_delta_k0':float(np.abs(mean-baseline[1]).mean())}
     rows.append(row)
     raw_predictions.append({'split':split,'task_id':task['task_id'],'repeat':repeat,'context_percentage':pct,'variant':variant,
                             'row_ids':task['row_id'][probe].cpu().tolist(),'truth':truth.tolist(),'base_mean':base.tolist(),'generated_mean':mean.tolist()})
     print(json.dumps(row),flush=True)
    if pct==max(percentages) and k:
     with torch.enable_grad():
      x=model._encode_task_x(task).detach()
      yc=task['y'][context].detach().clone().requires_grad_(True)
      context_h=model.context_encoder(x[context][None],model._to_diffusion_y(yc)[None])
      mu=model._from_diffusion_y(model._predict_mean(x[query][None],context_h,x[context][None],model._to_diffusion_y(yc)[None]))[0,positions,0]
      grad=torch.autograd.grad(mu.mean(),yc)[0]
      layer=model.context_encoder.token_mlp[0]
      h_x=x[context]@layer.weight[:,:-1].T
      h_y=(model._to_diffusion_y(yc.detach())*model.context_encoder.y_scale)@layer.weight[:,-1:].T
      with torch.no_grad():
       if model.mean_predictor.mode=='context_residual':
        adapter=model.mean_predictor.residual_adapter
        q=torch.nn.functional.normalize(adapter.metric(x[query][None]),dim=-1)
        keys=torch.nn.functional.normalize(adapter.metric(x[context][None]),dim=-1)
        weights=(q@keys.transpose(-1,-2)/adapter.log_temperature.exp().clamp(.01,10)).softmax(-1)[:,None]
       else:
        queries=model.mean_predictor.self_attention(model.mean_predictor.target_mlp(x[query][None]))
        _,weights=model.mean_predictor.cross_attention(queries,context_h,context_h,need_weights=True,average_attn_weights=False)
       weights=weights[:,:,positions]
       entropy=-(weights*weights.clamp_min(1e-12).log()).sum(-1)
      gradients.append({'split':split,'task_id':task['task_id'],'repeat':repeat,'uniform_y_shift_gain':float(grad.sum()),'absolute_y_gradient_sum':float(grad.abs().sum()),
                        'first_layer_y_rms':float(h_y.detach().square().mean().sqrt()),'first_layer_x_rms':float(h_x.detach().square().mean().sqrt()),
                        'normalized_attention_entropy':float(entropy.mean()/np.log(k)) if k>1 else 0,
                        'attention_mean_max_weight':float(weights.max(-1).values.mean())})
frame=pd.DataFrame(rows)
frame.to_csv(output/'context_ablation.csv',index=False)
(output/'context_sensitivity.json').write_text(json.dumps(gradients,indent=2))
(output/'predictions.json').write_text(json.dumps(raw_predictions,indent=2))
meta={'checkpoint':str(Path(args.checkpoint).resolve()),'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),'mean_mode':model.mean_predictor.mode,'args':vars(args),'fixed_targets':'Exclude the largest context set; query set, score targets, and random noise are identical across paired interventions','finetune':False}
(output/'metadata.json').write_text(json.dumps(meta,indent=2))
print('DONE',str(output.resolve()),flush=True)
