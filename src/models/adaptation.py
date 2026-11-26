"""Context-only, temporary adaptation of the direct diffusion yield head."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
import torch.nn.functional as F


def finetune_options(settings, model=None):
    saved = model.hparams.get("evaluation_cfg",{}) if model is not None else {}
    def setting(name, fallback):
        value=settings.get(name,saved.get(name,fallback))
        return saved.get(name,fallback) if value is None and model is not None else value
    enabled = settings.get("finetune", False)
    steps = setting("finetune_steps", 100)
    lr = setting("finetune_lr", 1e-3)
    nonlinear = model is not None and model.denoiser.yield_head_type == "mlp"
    prior = setting("finetune_prior_strength",None)
    prior = (0.0 if nonlinear else 32.0) if prior is None else prior
    objective = setting("finetune_objective",None) or ("trajectory" if nonlinear else "denoising")
    if objective not in {"trajectory", "prediction", "denoising"}:
        raise ValueError("finetune_objective must be trajectory, prediction or denoising")
    if not isinstance(enabled, bool):
        raise ValueError("finetune must be a boolean")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("finetune_steps must be a positive integer")
    if isinstance(lr, bool):
        raise ValueError("finetune_lr must be finite and positive")
    lr = float(lr)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("finetune_lr must be finite and positive")
    if isinstance(prior, bool) or not math.isfinite(float(prior)) or float(prior) < 0:
        raise ValueError("finetune_prior_strength must be finite and nonnegative")
    return dict(finetune=enabled, finetune_steps=steps, finetune_lr=lr,
                finetune_prior_strength=float(prior),finetune_objective=objective)


@torch.no_grad()
def trajectory_features(model, core, clean, cats, context, sampling_steps,final_only=False):
    """Observed Context as queries: features follow inference, never q(y_true)."""
    features, targets = [], []
    current = {}
    def inputs(module, args):
        current.update(noisy=args[1], time=args[3])
    def output_inputs(module, args):
        if final_only and int(current["time"][0])!=0:return
        features.append(args[0].detach().clone())
        noisy, time = current["noisy"], current["time"]
        a = model.diffusion.alpha_bars[time][:,None,None]
        truth=clean.expand_as(noisy)
        eps = (noisy-a.sqrt()*truth) / (1-a).sqrt()
        targets.append(model.diffusion.training_target(truth,eps,time)[...,-1].detach())
    handles = [model.denoiser.register_forward_pre_hook(inputs),
               model.denoiser.yield_head.register_forward_pre_hook(output_inputs)]
    nm,cm = model.masks(clean,"forward")
    try:
        model.sample(core,num_samples=4,known_numeric=clean,numeric_mask=nm,
            known_categorical=cats,categorical_mask=cm,context=context,
            sampling_steps=sampling_steps or min(20,model.diffusion.steps))
    finally:
        for handle in handles:handle.remove()
    return torch.cat([x.reshape(-1,x.shape[-1]) for x in features]),torch.cat([y.reshape(-1) for y in targets])


@torch.inference_mode(False)
def adapt_yield_head(model, task, context_indices, *, steps, lr, prior_strength=None,
                     objective=None,sampling_steps=None):
    """Return a private model fitted on observed Context, never on query labels.

    Fit the full two-layer yield MLP (or the legacy linear yield row), using the
    checkpoint's native x0/epsilon/v denoising target. Other output rows,
    categorical heads and the backbone remain unchanged. The returned copy is
    discarded after sampling; the original weights, modes, grads and RNG survive.
    An L2 prior towards the pretrained head weakens as Context grows. This avoids
    fitting an underdetermined linear head freely to only a handful of labels.
    """
    options = finetune_options(dict(finetune=True, finetune_steps=steps, finetune_lr=lr,
                                    finetune_prior_strength=prior_strength,finetune_objective=objective),model=model)
    steps,lr,prior_strength = options["finetune_steps"],options["finetune_lr"],options["finetune_prior_strength"]
    if not len(context_indices):
        raise ValueError("Finetuning requires nonempty Context")
    devices = [model.device.index or 0] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.autocast(device_type=model.device.type, enabled=False):
        adapted = deepcopy(model).float().eval().requires_grad_(False)
        with torch.no_grad():
            # Index first: unknown Target labels are never loaded for adaptation.
            core, clean, cats = adapted.task_values(task, context_indices)
            core, clean = core.detach().float().clone(), clean.detach().float().clone()
            cats = {n: v.detach().clone() for n, v in cats.items()}
            if not torch.isfinite(clean).all():
                raise ValueError("Observed Context values must be finite")
            context = adapted.denoiser.encode_context(core[:1], clean[:1], {n:v[:1] for n,v in cats.items()})
            if options["finetune_objective"] in {"trajectory","prediction"}:
                features,truth=trajectory_features(adapted,core,clean,cats,context,sampling_steps,
                    final_only=options["finetune_objective"]=="prediction")
            else:
                draws = 16
                times = ((torch.arange(draws, device=model.device) + torch.rand(draws, device=model.device))
                         * model.diffusion.steps / draws).long()
                core,clean=core.expand(draws,-1,-1),clean.expand(draws,-1,-1)
                cats={n:v.expand(draws,-1) for n,v in cats.items()}
                nm,cm=adapted.masks(clean,"forward")
                known=torch.where(nm,clean,torch.zeros_like(clean))
                noisy,noise=adapted.diffusion.q_sample(clean,times)
                noisy=torch.where(nm,clean,noisy)
                hidden=adapted.denoiser.features(core,noisy,cats,times,known,nm,cm,context,
                    adapted._auxiliary(core,noisy,cats,times,known,nm,cm))
                features=adapted.denoiser.numeric_features(hidden).detach()
                truth=adapted.diffusion.training_target(clean,noise,times)[...,-1].detach()
        head = adapted.denoiser.yield_head.requires_grad_(True)
        nonlinear=adapted.denoiser.yield_head_type=="mlp"
        originals=[p.detach().clone() for p in head.parameters()]
        # Layer-normalized features have squared norm about their dimension;
        # scale the isotropic parameter prior to the number of observed labels.
        prior_scale = prior_strength * (features.shape[-1]+1) / len(context_indices)
        optimizer = torch.optim.Adam(head.parameters(), lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                anchor = sum((p-p0).square().sum() if nonlinear else (p[-1]-p0[-1]).square().sum()
                             for p,p0 in zip(head.parameters(),originals))
                loss = F.mse_loss(head(features)[..., -1], truth) + prior_scale * anchor
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite Context finetuning loss")
                loss.backward()
                optimizer.step()
        if any(not torch.isfinite(p).all() for p in head.parameters()):
            raise FloatingPointError("Nonfinite adapted yield head")
        return adapted.requires_grad_(False)
