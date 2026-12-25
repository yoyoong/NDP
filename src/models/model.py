"""Direct-y and mixed (x,y) diffusion neural processes. New checkpoints only."""
from __future__ import annotations
from copy import deepcopy
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from .attention import JointDenoiser
from .diffusion import GaussianDiffusion, categorical_q_sample, categorical_step
from .adaptation import adapt_yield_head, finetune_options
from src.data.context import context_levels, context_size


class NeuralDiffusionProcess(nn.Module):
    checkpoint_schema = "direct-joint-ndp-v1"

    def __init__(self, model_cfg, diffusion_cfg, training_cfg, vocab_sizes,
                 categorical_names, continuous_dim, rxnfp_dim, context_ratios=(0.0,),
                 min_context=1, evaluation_cfg=None, feature_metadata=None, preprocessing=None,
                 context_type="percentages", context_num=None):
        super().__init__()
        self.hparams = deepcopy(dict(model_cfg=dict(model_cfg), diffusion_cfg=dict(diffusion_cfg),
            training_cfg=dict(training_cfg), vocab_sizes=dict(vocab_sizes), categorical_names=list(categorical_names),
            continuous_dim=continuous_dim, rxnfp_dim=rxnfp_dim, context_ratios=list(context_ratios),
            min_context=min_context, evaluation_cfg=dict(evaluation_cfg or {}),
            feature_metadata=feature_metadata, preprocessing=preprocessing,
            context_type=context_type, context_num=context_num))
        self.mode = diffusion_cfg.get("mode", "yield")
        if self.mode not in {"yield", "joint"}:
            raise ValueError("diffusion.mode must be yield or joint")
        self.names, self.vocab_sizes = list(categorical_names), dict(vocab_sizes)
        if list(vocab_sizes) != self.names:
            raise ValueError("vocab_sizes order must match categorical_names")
        self.continuous_dim, self.numeric_dim = continuous_dim, continuous_dim + 1
        self.context_ratios, self.min_context = list(context_ratios), min_context
        if not self.context_ratios or any(not 0 <= p < 1 for p in self.context_ratios):
            raise ValueError("Require context ratios in [0,1)")
        self.context_type = context_type
        self.context_num = context_levels(context_type, context_num if context_num is not None
                                          else [100 * p for p in context_ratios])
        self.training_cfg = dict(training_cfg)
        self.task_shift_std = float(training_cfg.get("task_shift_std",0.0))
        if not math.isfinite(self.task_shift_std) or self.task_shift_std < 0:
            raise ValueError("training.task_shift_std must be finite and nonnegative")
        self.terminal_yield_loss_weight=float(training_cfg.get("terminal_yield_loss_weight",0))
        if not math.isfinite(self.terminal_yield_loss_weight) or self.terminal_yield_loss_weight<0:
            raise ValueError("terminal_yield_loss_weight must be finite and nonnegative")
        self.preprocessing = deepcopy(preprocessing)
        self.validation_context_percentages = training_cfg.get("validation_context_percentages", [0])
        self.validation_context_num = context_levels(context_type, training_cfg.get(
            "validation_context_num", self.validation_context_percentages))
        self.validation_seed = int(training_cfg.get("validation_seed", 42))
        self.diffusion = GaussianDiffusion(**{k:v for k,v in diffusion_cfg.items()
            if k in {"steps", "beta_start", "beta_end", "schedule", "prediction_type"}})
        enc = (preprocessing or {}).get("encoder", {})
        if enc.get("mode") in ("graph", "hybrid"):
            # Learn local graph filters jointly with the diffusion loss.
            width = model_cfg["atom_hidden_dim"]
            self.atom_encoder = nn.Sequential(nn.Linear(len(enc["atom_center"]), width),
                                              nn.SiLU(), nn.Linear(width, width, bias=False))
            rxnfp_dim += width
        self.denoiser = JointDenoiser(rxnfp_dim, self.numeric_dim, vocab_sizes,
            hidden=int(model_cfg.get("hidden_dim",128)), heads=int(model_cfg.get("num_heads",4)),
            layers=int(model_cfg.get("layers",3)), embedding_dim=int(model_cfg.get("condition_embedding_dim",16)),
            dropout=float(model_cfg.get("dropout",0)), target_attention=bool(model_cfg.get("target_attention",False)),
            auxiliary_context=bool(model_cfg.get("auxiliary_context",True)),
            yield_head=model_cfg.get("yield_head","linear"),
            context_y_scale=model_cfg.get("context_y_scale",1.0),
            context_layers=model_cfg.get("context_layers",0))
        self.max_targets = int(training_cfg.get("max_target_points",128))
        self.max_context = int(training_cfg.get("max_context_points",64))
        if min(self.max_targets,self.max_context) < 1:
            raise ValueError("max_target_points and max_context_points must be positive")
        self.inverse_probability = float(training_cfg.get("inverse_probability",0.25))
        self.unconditional_probability = float(training_cfg.get("unconditional_probability",0.20))
        if min(self.inverse_probability,self.unconditional_probability) < 0 or self.inverse_probability+self.unconditional_probability > 1:
            raise ValueError("Invalid task-mask probabilities")
        self.auxiliary_fraction = float(model_cfg.get("auxiliary_fraction",0.5))
        if not 0 <= self.auxiliary_fraction <= 1:
            raise ValueError("auxiliary_fraction must be in [0,1]")

    @property
    def device(self):
        return next(self.parameters()).device

    @staticmethod
    def yield_to_state(y):
        return 2 * y - 1

    @staticmethod
    def state_to_yield(z):
        return ((z + 1) / 2).clamp(0,1)

    def task_values(self, task, indices, *, include_y=True):
        continuous = task["continuous"][indices]
        y = self.yield_to_state(task["y"][indices]) if include_y else continuous.new_zeros((len(indices),1))
        numeric = torch.cat([continuous,y],-1).unsqueeze(0)
        cats = {n:task["categorical"][n][indices].unsqueeze(0) for n in self.names}
        core = task["rxnfp"]
        core = core.expand(len(task["continuous"]),-1) if core.ndim==1 else core
        core = core[indices]
        if hasattr(self, "atom_encoder"):
            molecules = task["atom_pool"] @ self.atom_encoder(task["atom_features"])
            core = torch.cat((core, molecules[task["molecule_ids"][indices]]), dim=-1)
        return core.unsqueeze(0), numeric, cats

    def context(self, task, indices):
        if not len(indices):
            return None
        core, numeric, cats = self.task_values(task,indices)
        return self.denoiser.encode_context(core,numeric,cats)

    def masks(self, numeric, kind):
        nm = torch.zeros_like(numeric,dtype=torch.bool)
        cm = torch.zeros((*numeric.shape[:-1],len(self.names)),device=numeric.device,dtype=torch.bool)
        if kind=="forward":
            nm[...,:-1]=True
            cm[:]=True
        elif kind=="inverse":
            nm[...,-1]=True
        elif kind=="partial":
            nm=torch.rand_like(numeric)<0.5
            cm=torch.rand(cm.shape,device=nm.device)<0.5
            nm[...,-1]=False  # always retain at least one prediction target
        elif kind!="joint":
            raise ValueError("Unknown task mask")
        return nm,cm

    def _auxiliary(self, core, noisy, cats, timesteps, known, nm, cm):
        if not self.denoiser.auxiliary_context:
            return None
        higher=(timesteps+(self.diffusion.steps-1-timesteps)*self.auxiliary_fraction).long()
        ratio=self.diffusion.alpha_bars[higher]/self.diffusion.alpha_bars[timesteps]
        a=ratio[:,None,None]
        anum=a.sqrt()*noisy+(1-a).sqrt()*torch.randn_like(noisy)
        anum=torch.where(nm,known,anum)
        acat={n:torch.where(cm[...,i],cats[n],categorical_q_sample(cats[n],ratio,k))
              for i,(n,k) in enumerate(self.vocab_sizes.items())}
        return core,anum,acat,higher

    def denoise(self, core, noisy, cats, timesteps, known, nm, cm, context):
        return self.denoiser(core,noisy,cats,timesteps,known,nm,cm,context,
            self._auxiliary(core,noisy,cats,timesteps,known,nm,cm))

    def loss_for_indices(self, task, context_indices, target_indices, timestep=None, noise=None, kind=None):
        if len(target_indices)==0 or torch.isin(target_indices,context_indices).any():
            raise ValueError("Targets must be nonempty and disjoint from context")
        core,clean,cats=self.task_values(task,target_indices)
        if kind is None:
            u=float(torch.rand(()))
            kind="forward" if self.mode=="yield" else (
                "inverse" if u<self.inverse_probability else
                "joint" if u<self.inverse_probability+self.unconditional_probability else
                "forward" if u<0.9 else "partial")
        if self.mode=="yield" and kind!="forward":
            raise ValueError("yield-only mode trains forward queries")
        nm,cm=self.masks(clean,kind)
        known=torch.where(nm,clean,torch.zeros_like(clean))
        t=torch.randint(self.diffusion.steps,(1,),device=self.device) if timestep is None else timestep
        noisy,eps=self.diffusion.q_sample(clean,t,noise)
        noisy=torch.where(nm,clean,noisy)
        noised_cats={n:torch.where(cm[...,i],cats[n],categorical_q_sample(cats[n],self.diffusion.alpha_bars[t],k))
            for i,(n,k) in enumerate(self.vocab_sizes.items())}
        output,logits=self.denoise(core,noisy,noised_cats,t,known,nm,cm,self.context(task,context_indices))
        errors=(output-self.diffusion.training_target(clean,eps,t)).square()
        ymask=~nm[...,-1]
        yloss=errors[...,-1][ymask].mean() if ymask.any() else output.sum()*0
        xmask=~nm[...,:-1]
        xloss=errors[...,:-1][xmask].mean() if xmask.any() else output.sum()*0
        categorical_losses=[]
        for i,n in enumerate(self.names):
            unknown=~cm[...,i]
            if unknown.any():
                categorical_losses.append(F.cross_entropy(logits[n][unknown],cats[n][unknown]))
        catloss=torch.stack(categorical_losses).mean() if categorical_losses else output.sum()*0
        loss=(float(self.training_cfg.get("yield_loss_weight",1))*yloss+
              float(self.training_cfg.get("continuous_loss_weight",1))*xloss+
              float(self.training_cfg.get("categorical_loss_weight",1))*catloss)
        losses={"loss":loss,"yield_loss":yloss,"continuous_loss":xloss,"categorical_loss":catloss}
        if timestep is None and self.terminal_yield_loss_weight:
            # Reweight the terminal direct-y objective using the same denoiser.
            # The explicit time prevents recursive augmentation of this call.
            terminal=self.loss_for_indices(task,context_indices,target_indices,
                timestep=torch.tensor([self.diffusion.steps-1],device=self.device),kind="forward")["yield_loss"]
            losses={**losses,"loss":loss+self.terminal_yield_loss_weight*terminal,
                    "terminal_yield_loss":terminal}
        return losses

    @classmethod
    def from_yield_task(cls, task, config, preprocessing=None):
        """Construct the regular forward NDP for a pooled experimental table."""
        sizes = {k: int(v.max()) + 1 for k, v in task["categorical"].items()}
        return cls(config["model"], config["diffusion"], config["training"], sizes,
                   list(sizes), 0, task["rxnfp"].shape[1], evaluation_cfg=config["evaluation"],
                   preprocessing=preprocessing)

    def fit_yield_steps(self, task):
        """Fixed-budget updates with replacement, without validation-set selection."""
        cfg = self.training_cfg
        opt = torch.optim.AdamW(self.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=cfg["min_lr"])
        empty = torch.empty(0, dtype=torch.long, device=self.device)
        self.train()
        for _ in range(cfg["steps"]):
            idx = torch.randint(len(task["y"]), (cfg["batch_size"],), device=self.device)
            opt.zero_grad(set_to_none=True)
            loss = self.loss_for_indices(task, empty, idx, kind="forward")["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite NDP loss")
            loss.backward()
            opt.step()
            scheduler.step()
        return self.eval()

    def role_task(self, frame):
        """Encode raw SMILES with this checkpoint's fitted role and regression."""
        from src.models.role_transfer import role_task
        return role_task(self.preprocessing, frame, device=self.device)

    def training_task_loss(self,task):
        n=len(task["y"])
        permutation=torch.randperm(n,device=self.device)
        level=self.context_num[int(torch.randint(len(self.context_num),(1,)))]
        k=min(self.max_context,context_size(n,level,self.context_type,self.min_context),n-1)
        if self.training and k and self.task_shift_std:
            # Original RDNP episode augmentation: C and T share the same shift.
            # Keep empty-Context episodes on the real response distribution.
            shift=torch.randn((),device=task["y"].device)*self.task_shift_std
            task={**task,"y":(task["y"]+shift).clamp(0,1)}
        return self.loss_for_indices(task,permutation[:k],permutation[k:k+self.max_targets])

    @torch.no_grad()
    def sample(self,core,*,num_samples=1,known_numeric=None,numeric_mask=None,
               known_categorical=None,categorical_mask=None,context=None,sampling_steps=None,eta=0.0):
        """Masks are True for observed fields, which remain exact clean conditions.

        This is a mask-conditional model TRAINED with clean observed side
        information. It does not clamp clean data into an unconditional kernel.
        """
        if num_samples<1:
            raise ValueError("num_samples must be positive")
        if core.ndim==2:
            core=core.unsqueeze(0)
        if core.shape[0] not in {1,num_samples}:
            raise ValueError("core batch must be 1 or num_samples")
        core=core.expand(num_samples,-1,-1)
        shape=(*core.shape[:-1],self.numeric_dim)
        known=torch.zeros(shape,device=self.device) if known_numeric is None else known_numeric.to(self.device).expand(shape)
        nm=torch.zeros(shape,device=self.device,dtype=torch.bool) if numeric_mask is None else numeric_mask.to(self.device).expand(shape)
        cmshape=(*core.shape[:-1],len(self.names))
        cm=torch.zeros(cmshape,device=self.device,dtype=torch.bool) if categorical_mask is None else categorical_mask.to(self.device).expand(cmshape)
        observed={n:(known_categorical or {}).get(n,torch.zeros(core.shape[1],device=self.device,dtype=torch.long)).to(self.device).expand(core.shape[:-1]) for n in self.names}
        if self.mode=="yield" and (not nm[...,:-1].all() or not cm.all()):
            raise ValueError("yield mode requires all reaction conditions to be observed")
        if not torch.isfinite(known[nm]).all():
            raise ValueError("Known fields must be finite")
        known=torch.where(nm,known,torch.zeros_like(known))
        state=torch.where(nm,known,torch.randn(shape,device=self.device))
        cats={n:torch.where(cm[...,i],observed[n],torch.randint(k,core.shape[:-1],device=self.device))
              for i,(n,k) in enumerate(self.vocab_sizes.items())}
        times=self.diffusion.schedule(sampling_steps).tolist()
        for i,t in enumerate(times):
            ts=torch.full((num_samples,),t,device=self.device,dtype=torch.long)
            output,logits=self.denoise(core,state,cats,ts,known,nm,cm,context)
            # The missing/OOV token is useful for forward evaluation but is not
            # a reagent to propose unless it actually occurred in training.
            for name,allowed in (self.preprocessing or {}).get("allowed_category_ids",{}).items():
                valid=torch.zeros(self.vocab_sizes[name],device=self.device,dtype=torch.bool)
                valid[allowed]=True
                logits[name]=logits[name].masked_fill(~valid,-torch.inf)
            previous=times[i+1] if i+1<len(times) else -1
            state=torch.where(nm,known,self.diffusion.step(state,output,t,previous,eta))
            ap=self.diffusion.alpha_bars[previous] if previous>=0 else 1.0
            cats={n:torch.where(cm[...,j],observed[n],categorical_step(cats[n],logits[n],self.diffusion.alpha_bars[t],ap))
                  for j,n in enumerate(self.names)}
        if not torch.isfinite(state).all():
            raise FloatingPointError("Nonfinite generated state")
        return {"continuous":state[...,:-1], "y":self.state_to_yield(state[...,-1]),
                "categorical":cats}

    @torch.no_grad()
    def sample_task(self,task,context_indices,target_indices,num_samples,sampling_steps=None,
                    eta=0.0,sample_batch_size=None,*,finetune=False,finetune_steps=None,finetune_lr=None,
                    finetune_prior_strength=None,finetune_objective=None):
        """Forward prediction, optionally adapting a private yield head on Context."""
        options=finetune_options(dict(finetune=finetune,finetune_steps=finetune_steps,finetune_lr=finetune_lr,
                                     finetune_prior_strength=finetune_prior_strength,
                                     finetune_objective=finetune_objective),model=self)
        if num_samples<1 or (sample_batch_size is not None and sample_batch_size<1):
            raise ValueError("Sample counts must be positive")
        for indices in (context_indices,target_indices):
            if (indices.ndim!=1 or indices.dtype not in {torch.int32,torch.int64} or
                (indices<0).any() or (indices>=len(task["continuous"])).any()):
                raise ValueError("Context/Target indices must be 1D integer indices within task bounds")
        if not len(target_indices) or torch.isin(target_indices,context_indices).any():
            raise ValueError("Targets must be nonempty and disjoint from context")
        if options["finetune"] and len(context_indices):
            adapted=adapt_yield_head(self,task,context_indices,steps=options["finetune_steps"],lr=options["finetune_lr"],
                                    prior_strength=options["finetune_prior_strength"],
                                    objective=options["finetune_objective"],sampling_steps=sampling_steps)
            return adapted.sample_task(task,context_indices,target_indices,num_samples,sampling_steps,
                eta,sample_batch_size)
        return self._sample_yield_targets(task,target_indices,num_samples,sampling_steps,eta,
            sample_batch_size,memory=self.context(task,context_indices))

    @torch.no_grad()
    def predict_yield(self,task,target_indices,num_samples,sampling_steps=None,
                      eta=0.0,sample_batch_size=None):
        """Predict target yields from known reaction inputs using fixed weights."""
        if num_samples<1 or (sample_batch_size is not None and sample_batch_size<1):
            raise ValueError("Sample counts must be positive")
        if (target_indices.ndim!=1 or target_indices.dtype not in {torch.int32,torch.int64} or
            (target_indices<0).any() or (target_indices>=len(task["continuous"])).any() or
            not len(target_indices)):
            raise ValueError("Targets must be nonempty 1D integer indices within task bounds")
        draws = self._sample_yield_targets(task,target_indices,num_samples,sampling_steps,eta,sample_batch_size)
        if "profile_weight" in task:
            # One deterministic profile per target. Affine blending preserves the
            # original point estimate while allowing ordinary sample reporting.
            weight = task["profile_weight"][target_indices]
            draws = (1 - weight) * draws + weight * task["profile"][target_indices]
        return draws

    def _sample_yield_targets(self,task,target_indices,num_samples,sampling_steps,eta,sample_batch_size,
                             *,memory=None):
        core,values,cats=self.task_values(task,target_indices,include_y=False)
        nm,cm=self.masks(values,"forward")
        chunks=[]
        sample_batch_size=sample_batch_size or num_samples
        query_batch=int(self.hparams["evaluation_cfg"].get("query_batch_size",128))
        for start in range(0,len(target_indices),query_batch):
            stop=start+query_batch
            draws=[]
            for s in range(0,num_samples,sample_batch_size):
                draws.append(self.sample(core[:,start:stop],num_samples=min(sample_batch_size,num_samples-s),
                    known_numeric=values[:,start:stop],numeric_mask=nm[:,start:stop],
                    known_categorical={n:v[:,start:stop] for n,v in cats.items()},categorical_mask=cm[:,start:stop],
                    context=memory,sampling_steps=sampling_steps,eta=eta)["y"])
            chunks.append(torch.cat(draws,0))
        if not chunks:
            raise ValueError("Targets must be nonempty")
        samples=torch.cat(chunks,1)
        return samples

    @torch.no_grad()
    def generate_task(self,task,context_indices,core_index=0,*,num_samples=64,target_y=None,
                      fixed_conditions=None,sampling_steps=None):
        """Generate conditions using a fixed core; never read target x or target y."""
        if self.mode!="joint":
            raise ValueError("Condition generation requires diffusion.mode=joint")
        core=task["rxnfp"]
        core=core if core.ndim==1 else core[core_index]
        known=core.new_zeros((1,1,self.numeric_dim))
        nm=torch.zeros_like(known,dtype=torch.bool)
        cm=torch.zeros((1,1,len(self.names)),device=self.device,dtype=torch.bool)
        cats={n:torch.zeros((1,1),device=self.device,dtype=torch.long) for n in self.names}
        if target_y is not None:
            if not math.isfinite(float(target_y)) or not 0<=target_y<=1:
                raise ValueError("target_y must lie in [0,1]")
            known[...,-1]=2*target_y-1
            nm[...,-1]=True
        continuous_names=(self.preprocessing or {}).get("continuous_columns",[])
        for name,value in (fixed_conditions or {}).items():
            if name in self.names:
                index=self.names.index(name)
                vocab=(self.preprocessing or {}).get("vocabs",{}).get(name,{})
                value=vocab[value] if isinstance(value,str) else int(value)
                if not 0<=value<self.vocab_sizes[name]:
                    raise ValueError(f"Unknown category for {name}")
                cats[name][:]=value
                cm[...,index]=True
            elif name in continuous_names:
                index=continuous_names.index(name)
                stats=self.preprocessing["continuous_stats"][name]
                known[...,index]=(float(value)-stats["mean"])/stats["std"]
                nm[...,index]=True
            else:
                raise ValueError(f"Unknown fixed condition: {name}")
        return self.sample(core.reshape(1,1,-1),num_samples=num_samples,known_numeric=known,numeric_mask=nm,
            known_categorical=cats,categorical_mask=cm,context=self.context(task,context_indices),
            sampling_steps=sampling_steps)

    def save_checkpoint(self,path,**extra):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+".tmp")
        torch.save({"schema":self.checkpoint_schema,"hyper_parameters":self.hparams,"state_dict":self.state_dict(),**extra},temporary)
        temporary.replace(path)

    @classmethod
    def load_from_checkpoint(cls,path,map_location="cpu",**kwargs):
        payload=torch.load(path,map_location=map_location,weights_only=False)
        if payload.get("schema")!=cls.checkpoint_schema:
            raise ValueError("This is a residual/legacy checkpoint; direct/joint diffusion requires new training")
        model=cls(**payload["hyper_parameters"])
        model.load_state_dict(payload["state_dict"],strict=True)
        return model
