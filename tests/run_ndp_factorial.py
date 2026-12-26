"""Reproduce the 41 molecular holdouts using the project's NeuralDiffusionProcess."""
import argparse
from copy import deepcopy
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import torch
from torch import nn
import yaml

from src.data.splits import read_split_manifest
from src.features.ndp_ablation import canonical, encode, ridge_predictions
from src.models.model import NeuralDiffusionProcess
from src.scripts.run_yield_prediction import NAMED_SPLITS, REACTANT_SPLITS
from src.util.artifacts import ROOT


DATA = ROOT / "data"
SEED = 2026
ALPHAS = (.03, .3, 3., 30.)


def read_part(directory, manifest, part):
    path = directory / f"{part}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["prepared"]["csv_sha256"][part]:
        raise ValueError(f"Unexpected data changes in {path}")
    df = pd.read_csv(path, keep_default_na=False, usecols=lambda c: c != "product")
    df["row_id"] = manifest["row_indices"][part]
    return df


def named_path(name):
    root = DATA / "buchwald_hartwig_ahneman"
    if name in REACTANT_SPLITS and not (root / name / "split.json").exists():
        root /= "OOD_split_reactants"
    return root / name


def normalize(frame, roles):
    frame = frame[["row_id", *roles, "yield"]].copy()
    for role in roles:
        frame[role] = frame[role].map(canonical)
    if not frame["yield"].between(0, 1).all():
        raise ValueError("Expected fractional yields")
    return frame


def validate(train, test, role):
    if set(train[role]) & set(test[role]):
        raise ValueError(f"Shared {role} in train and test")
    if pd.concat([train, test]).row_id.duplicated().any():
        raise ValueError("Repeated source row")


def grouped(full, dataset, role, prefix):
    names = np.array(sorted(full[role].unique()))
    if "__NONE__" in names:
        raise ValueError(f"Unidentified {role} cannot form an OOD fold")
    for i, (_, held) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(names), 1):
        mask = full[role].isin(names[held])
        train, test = full[~mask], full[mask]
        validate(train, test, role)
        yield f"{prefix}_{i}", dataset, role, train, test


def folds(selected=None):
    directory = DATA / "buchwald_hartwig_ahneman"
    for name in NAMED_SPLITS:
        if selected and name not in selected:
            continue
        folder = named_path(name)
        role = "reactants" if name in REACTANT_SPLITS else "additive"
        meta = read_split_manifest(folder)
        roles = ["reactants", "catalyst", "ligand", "base", "additive"]
        train, test = [normalize(read_part(folder, meta, p), roles) for p in ("train", "test")]
        validate(train, test, role)
        yield name, "ahneman", role, train, test
    for dataset in ("rinehart", "neves"):
        if selected and not any(k.startswith(dataset + "_") for k in selected):
            continue
        folder = DATA / f"buchwald_hartwig_{dataset}" / "Random_split_70_30" / "Random1"
        meta = read_split_manifest(folder)
        # Reconstruct the entire table before allocating whole catalyst identities.
        # These legacy splits alias 10% of train as val. Count each source ID once.
        full = pd.concat([read_part(folder, meta, p) for p in ("train", "val", "test")]).drop_duplicates()
        full = normalize(full.sort_values("row_id"), ["reactants", "base", "solvent", "catalyst"])
        yield from grouped(full, dataset, "catalyst", dataset)
        if dataset == "rinehart":
            # All electrophiles in this collection are aryl bromides.
            components = full.reactants.str.split(".", regex=False)
            if not all(len(pair) == 2 and sum("Br" in s for s in pair) == 1 for pair in components):
                raise ValueError("Cannot separate Rinehart aryl bromides and amines")
            split = full.copy()
            split["aryl"] = components.map(lambda pair: next(s for s in pair if "Br" in s))
            split["amine"] = components.map(lambda pair: next(s for s in pair if "Br" not in s))
            for role in ("aryl", "amine"):
                yield from grouped(split, dataset, role, f"{dataset}_{role}")

    # Additional transfer checks use whole held-out ligands and bases.
    sources = [("ahneman", "ligand", directory / "Test1"),
               ("nielsen", "base", DATA / "deoxyfluorination_nielsen/Random_split_70_30/Random1")]
    for dataset, role, folder in sources:
        if selected and not any(k.startswith(f"{dataset}_{role}_") for k in selected):
            continue
        meta = read_split_manifest(folder)
        parts = meta["prepared"]["csv_sha256"]
        full = pd.concat([read_part(folder, meta, p) for p in parts]).drop_duplicates()
        fields = ["reactants", "catalyst", "ligand", "base", "additive"] if role == "ligand" else ["reactants", "base"]
        full = normalize(full.sort_values("row_id"), fields)
        for i, molecule in enumerate(sorted(full[role].unique()), 1):
            mask = full[role] == molecule
            train, test = full[~mask], full[mask]
            validate(train, test, role)
            yield f"{dataset}_{role}_{i}", dataset, role, train, test


def inner_split(train, role):
    """Hold out entire molecular identities, without consulting yields."""
    names = np.array(sorted(train[role].unique()))
    if len(names) < 3:
        raise ValueError("Too few training identities")
    _, indices = next(KFold(min(len(names), 5), shuffle=True, random_state=SEED).split(names))
    held = train[role].isin(names[indices])
    return train.loc[~held], train.loc[held]


def make_model(cfg, size, vocabs, encoding):
    torch.manual_seed(cfg["seed"])
    model = NeuralDiffusionProcess(cfg["model"], cfg["diffusion"], cfg["training"], vocabs,
                                  list(vocabs), 0, size, evaluation_cfg=cfg["evaluation"])
    if encoding == "onehot":
        # Pad with zeros to retain the same input layer and initialization.
        for emb in model.denoiser.embeddings.values():
            if emb.num_embeddings > emb.embedding_dim:
                raise ValueError("One-hot code exceeds the configured embedding width")
            emb.weight.requires_grad_(False)
            emb.weight.copy_(torch.eye(emb.num_embeddings, emb.embedding_dim))
    return model


def restrict_linear(model, train, query):
    """Skip identically zero train columns without losing unseen query activations.

    The original AdamW multiplier 1-1e-4*1e-4 rounds to one in float32.
    Frozen inactive columns retain their initial values for validation/inference.
    """
    module = model.denoiser.core[0]
    active = train["rxnfp"].ne(0).any(0)
    if active.all():
        return train, query, None
    with torch.no_grad():
        x = query["rxnfp"]
        unseen = ~active & x.ne(0).any(0)
        fixed = x[:, unseen] @ module.weight[:, unseen].T
        module.weight = nn.Parameter(module.weight[:, active].contiguous())
        module.in_features = int(active.sum())
    return (dict(train, rxnfp=train["rxnfp"][:, active].contiguous()),
            dict(query, rxnfp=x[:, active].contiguous()), fixed)


@torch.no_grad()
def predict(model, query, fixed, cfg, samples, seed):
    """Cache the deterministic first projection across all diffusion steps."""
    model.eval()
    core = model.denoiser.core
    x = core[0](query["rxnfp"])
    if fixed is not None:
        x = x + fixed
    query = dict(query, rxnfp=core[2](core[1](x)))
    model.denoiser.core = nn.Identity()
    try:
        ev = cfg["evaluation"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            draws = model.predict_yield(query, torch.arange(len(x)), samples,
                                         sampling_steps=ev["sampling_steps"],
                                         sample_batch_size=ev["sample_batch_size"])
        return draws.double().mean(0).numpy()
    finally:
        model.denoiser.core = core


def batches(groups, n, size):
    if groups is None:
        yield from torch.randperm(n).split(size)
    else:
        for i in torch.randperm(len(groups)).tolist():
            group = groups[i]
            yield group[torch.randperm(len(group))[:size]]


def solve_blend(truth, network, regressions):
    """Fit one nonnegative convex weight per training split by validation MSE."""
    candidates = []
    for alpha, ridge in regressions.items():
        delta = ridge - network
        weight = float(np.clip((truth - network) @ delta / max(1e-15, delta @ delta), 0, 1))
        value = network + weight * delta
        candidates.append(dict(alpha=alpha, weight=weight, blend_r2=float(r2_score(truth, value))))
    return max(candidates, key=lambda a: a["blend_r2"])


def fit_ndp(cfg, train, query, sizes, encoding, groups, val, selection, progress):
    tr = cfg["training"]
    model = make_model(cfg, train["rxnfp"].shape[1], sizes, encoding)
    if np.float32(1 - tr["lr"] * tr["weight_decay"]) != 1.:
        raise ValueError("The zero-column optimization requires the original AdamW settings")
    train, query, fixed = restrict_linear(model, train, query)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], fused=True)
    empty = torch.empty(0, dtype=torch.long)
    best, wait, choice = -np.inf, 0, None
    stop = tr["max_epochs"] if val is not None else selection["epoch"]
    for epoch in range(1, stop + 1):
        model.train()
        for idx in batches(groups, len(train["y"]), model.max_targets):
            opt.zero_grad(set_to_none=True)
            loss = model.loss_for_indices(train, empty, idx)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite NDP loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr["gradient_clip_val"])
            opt.step()
        if epoch % 100 == 0:
            progress.write_text(str(epoch))
        if val is not None and (epoch % tr["check_val_every_n_epoch"] == 0 or epoch == stop):
            values = predict(model, query, fixed, cfg, tr["validation_samples"], SEED)
            score = float(r2_score(val, values))
            if score > best:
                best, wait = score, 0
                choice = dict(epoch=epoch, ndp_r2=score)
                best_state = deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= tr["patience"]:
                    break
    if val is not None:
        model.load_state_dict(best_state)
        return choice, predict(model, query, fixed, cfg, cfg["evaluation"]["num_samples"], SEED + 10000)
    return predict(model, query, fixed, cfg, cfg["evaluation"]["num_samples"], SEED + 10000)


def job(args):
    name, dataset, role, train, test, cfg, settings, root, svd, encoding, selection = args
    torch.set_num_threads(1)
    variant = ("svd" if svd else "raw") + "_" + encoding
    folder = root / name
    folder.mkdir(exist_ok=True, parents=True)
    stage = "select" if selection is None else "evaluate"
    dest = folder / f"{stage}_{variant}.json"
    progress = dest.with_suffix(".epoch")
    if stage == "select":
        train, test = inner_split(train, role)
    conditions = [c for c in ("catalyst", "ligand", "base", "solvent", "additive") if c in train]
    x = test[["reactants", *conditions]]
    fit, query, sizes = encode(train, x, conditions, settings, svd, SEED)
    groups = None
    if dataset == "ahneman":
        groups = [torch.as_tensor(idx) for idx in train.groupby("reactants").indices.values()]
    base = dict(split=name, dataset=dataset, role=role, variant=variant, features=fit["rxnfp"].shape[1],
                n_train=len(train), n_query=len(test))
    if selection is None:
        truth = test["yield"].to_numpy()
        chosen, network = fit_ndp(cfg, fit, query, sizes, encoding, groups, truth, None, progress)
        regressions = ridge_predictions(fit, query, sizes, ALPHAS)
        result = dict(**base, **chosen, **solve_blend(truth, network, regressions),
                      validation_ndp_r2=float(r2_score(truth, network)), held=sorted(test[role].unique()))
    else:
        network = fit_ndp(cfg, fit, query, sizes, encoding, groups, None, selection, progress)
        alpha = selection["alpha"]
        ridge = ridge_predictions(fit, query, sizes, [alpha])[alpha]
        blend = network + selection["weight"] * (ridge - network)
        truth = test["yield"].to_numpy()
        frame = pd.DataFrame(dict(row_id=test.row_id, true_yield=truth, ndp=network, ridge=ridge, blend=blend))
        frame.to_csv(folder / f"{variant}.csv", index=False)
        result = dict(**base, scores={k: dict(r2=float(r2_score(truth, pred)),
                      mae=float(100*np.mean(np.abs(truth-pred))), rmse=float(100*np.mean((truth-pred)**2)**.5))
                      for k,pred in (("ndp",network),("ridge",ridge),("blend",blend))})
    dest.write_text(json.dumps(result, indent=2, allow_nan=False))
    progress.unlink(missing_ok=True)
    print(f"{stage} {name} {variant} done", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/ablation/ndp_factorial")
    parser.add_argument("--splits", nargs="+")
    parser.add_argument("--phase", choices=("all", "select", "evaluate"), default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT/"configs/yield_predict.yaml").read_text())
    settings = yaml.safe_load((ROOT/"configs/data.yaml").read_text())["features"]["role_aware_morgan"]
    if cfg["seed"] != SEED or cfg["training"]["task_batch_size"] != 1 or cfg["training"]["ema_decay"] != 0:
        raise ValueError("Expected the original NDP seed, task batching and EMA settings")
    root = args.output / "smoke" if args.smoke else args.output
    if args.smoke:
        cfg["training"].update(max_epochs=2, check_val_every_n_epoch=1)
        cfg["evaluation"].update(num_samples=2)
        args.splits = args.splits or ["Halide_I"]
    root.mkdir(exist_ok=True, parents=True)
    names = set(args.splits or [])
    data = [f for f in folds(names) if not names or f[0] in names]
    if not data or names - {f[0] for f in data}:
        raise ValueError("Invalid split names")
    keys = {}
    for name, ds, role, train, test in data:
        keys[name] = hashlib.sha256(train.to_csv(index=False).encode()).hexdigest()
    info = dict(training_sha256=keys, config=cfg, morgan=settings, alphas=list(ALPHAS))
    for phase in ("select", "evaluate"):
        if args.phase not in ("all", phase):
            continue
        selected = {}
        if phase == "evaluate":
            frozen = json.loads((root/"frozen.json").read_text())
            if info != frozen["info"]:
                raise ValueError("Training data or config changed after selection")
            selected = {(s["split"], s["variant"]): s for s in frozen["choices"]}
        else:
            (root/"frozen.json").unlink(missing_ok=True)
            (root/"config.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
        jobs = []
        for name, ds, role, train, test in sorted(data,key=lambda d: -len(d[3])):
            if phase == "evaluate":
                (root/name/"split.json").write_text(json.dumps(dict(train_ids=train.row_id.tolist(),
                    test_ids=test.row_id.tolist(),held=sorted(test[role].unique())),indent=2))
            for svd in [False, True]:
                for encoding in ["embedding", "onehot"]:
                    variant = ("svd" if svd else "raw") + "_" + encoding
                    choice = selected[name,variant] if phase == "evaluate" else None
                    jobs.append((name,ds,role,train,test if choice else None,cfg,settings,root,svd,encoding,choice))
        results = []
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
            futures = [pool.submit(job, j) for j in jobs]
            for f in as_completed(futures):
                results.append(f.result())
        results.sort(key=lambda s:(s["split"],s["variant"]))
        if phase == "select":
            (root/"frozen.json").write_text(json.dumps(dict(info=info,choices=results),indent=2,allow_nan=False))
            pd.DataFrame(results).to_csv(root/"selection.csv", index=False)
            print("Frozen",len(results),flush=True)
        else:
            records=[]
            for row in results:
                metrics=row.pop("scores")
                records.extend(dict(**row,method=k,**v) for k,v in metrics.items())
            table=pd.DataFrame(records)
            table.to_csv(root/"metrics.csv",index=False)
            summary=table.groupby(["variant","method"])[["r2","mae","rmse"]].mean()
            summary.to_csv(root/"means.csv")
            print(summary.round(5).to_string())


if __name__ == "__main__":
    main()
