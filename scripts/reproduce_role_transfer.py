"""Reproduce the 41 molecular holdouts using the project's NeuralDiffusionProcess."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
import torch
import yaml

from src.data.prepared import read_prepared_table
from src.data.splits import read_split_manifest
from src.features.role_transfer import canonical, fingerprint
from src.metrics.regression import point_regression_metrics
from src.models.model import NeuralDiffusionProcess
from src.models.role_transfer import fit_profiles, role_task, train_model, predict, select_model
from src.scripts.run_yield_prediction import NAMED_SPLITS, REACTANT_SPLITS
from src.util.artifacts import ROOT, local_path


DATA = ROOT / "data"
SEED = 2026


def read_part(directory, manifest, part):
    df = read_prepared_table(directory, manifest, part)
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
        roles = ["reactants", "ligand", "base", "additive"]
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
            split = full.drop(columns="reactants")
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
        fields = ["reactants", "ligand", "base", "additive"] if role == "ligand" else ["reactants", "base"]
        full = normalize(full.sort_values("row_id"), fields)
        for i, molecule in enumerate(sorted(full[role].unique()), 1):
            mask = full[role] == molecule
            train, test = full[~mask], full[mask]
            validate(train, test, role)
            yield f"{dataset}_{role}_{i}", dataset, role, train, test


def morgan_control(fold, config):
    from src.features.morgan_features import generate_role_aware_morgan

    name, dataset, _, train, test = fold
    if dataset == "ahneman":
        directory = named_path(name if name in NAMED_SPLITS else "Test1")
        cats = ["ligand", "base", "additive"]
    else:
        ds = "deoxyfluorination_nielsen" if dataset == "nielsen" else f"buchwald_hartwig_{dataset}"
        directory = DATA / ds / "Random_split_70_30" / "Random1"
        cats = ["base"] if dataset == "nielsen" else ["catalyst", "base", "solvent"]
    meta = read_split_manifest(directory)
    parts = [read_part(directory, meta, p) for p in meta["prepared"]["csv_sha256"]]
    all_rows = pd.concat(parts).drop_duplicates().set_index("row_id", verify_integrity=True)
    full = all_rows.loc[np.r_[train.row_id, test.row_id]]
    if not np.allclose(full["yield"].iloc[:len(train)], train["yield"]):
        raise ValueError("Morgan control training row order mismatch")
    agents = full[[c for c in full if c not in {"yield", "reactants", "product"}]]
    reactions = full.reactants + ">" + agents.agg(".".join, axis=1) + ">" + full["product"]
    fp = generate_role_aware_morgan(reactions, meta["prepared"]["features"]["role_aware_morgan"])
    # Index zero is reserved for previously unseen identities, including the
    # held-out role if it is categorical. Its SMILES still enter the fingerprint.
    ids = {}
    for c in cats:
        lookup = {value: i + 1 for i, value in enumerate(sorted(set(full[c].iloc[:len(train)])))}
        ids[c] = torch.tensor([lookup.get(s, 0) for s in full[c]])

    def task(part):
        x = fp[part]
        return dict(rxnfp=x, continuous=torch.empty(len(x), 0),
                    categorical={k: v[part] for k, v in ids.items()})

    inputs = task(slice(len(train)))
    inputs["y"] = torch.tensor(train["yield"].to_numpy()[:, None], dtype=torch.float32)
    return predict(train_model(inputs, config), task(slice(len(train), None)), config)


def training_key(name, dataset, role, train, config):
    """Fingerprint development inputs without reading any held-out rows."""
    key = hashlib.sha256(json.dumps([name, dataset, role, config], sort_keys=True).encode())
    key.update(train.to_csv(index=False).encode())
    return key.hexdigest()


def fields_for(train, role):
    return [k for k in train if k not in (role, "yield", "row_id")]


def select_fold(job):
    name, dataset, role, train, config, root = job
    torch.set_num_threads(1)
    result = select_model(train, role, fields_for(train, role), config)
    result["training_key"] = training_key(name, dataset, role, train, config)
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"{name} selected {result['selected']}", flush=True)
    return result


def selection_stage(jobs, cfg, root, workers):
    # Workers receive only each outer training set. Finish every selection
    # before dispatching any prediction or scoring job.
    args = [(name, ds, role, t, cfg, root) for name, ds, role, t, _ in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        selected = list(pool.map(select_fold, args))
    scores = [dict(split=job[0], **row) for job, result in zip(jobs, selected)
              for row in result["scores"]]
    if scores:
        pd.DataFrame(scores).to_csv(root / "inner_scores.csv", index=False)
    else:
        (root / "inner_scores.csv").unlink(missing_ok=True)
    frozen = {job[0]: dict(key=result["training_key"], **result["selected"])
              for job, result in zip(jobs, selected)}
    (root / "frozen.json").write_text(json.dumps(frozen, indent=2, allow_nan=False))
    print(f"Frozen {len(frozen)} selections", flush=True)


def best_for(result, mode):
    candidates = [s for s in result["scores"] if s["encoder"] == mode]
    winner = max(candidates, key=lambda x: x["validation_r2"])
    return {k: winner[k] for k in ("encoder", "ridge", "profile_weight")}


def evaluate_fold(job):
    fold, config, root, full, selection = job
    torch.set_num_threads(1)
    name, dataset, role, train, test = fold
    folder = root / name
    fields = fields_for(train, role)
    inputs = test[[role, *fields]]
    info = dict(dataset=dataset, role=role, split=name)
    identity = dict(**info, seed=SEED, train_ids=train.row_id.tolist(), test_ids=test.row_id.tolist(),
                    held=sorted(test[role].unique()))
    (folder / "split.json").write_text(json.dumps(identity, indent=2))
    chosen = selection["selected"]
    historical = "max_profile_weight" in chosen
    modes = [chosen["encoder"]]
    if full and selection["scores"]:
        modes = config["selection"]["encoders"]
    elif full and historical and chosen["encoder"] == "rich":
        modes = ["morgan", "rich"]
    values, predictions = {}, {}
    if full:
        values["full_morgan_ndp"] = morgan_control(fold, config)
        trees = ExtraTreesRegressor(n_estimators=100, max_features=0.33, random_state=SEED)

        def tree_inputs(frame):
            x = np.stack([fingerprint(s) for s in frame[role]])
            for key in fields:
                names = np.array(sorted(train[key].unique()))
                one_hot = frame[key].to_numpy()[:, None] == names[None, :]
                x = np.column_stack((x, one_hot))
            return x

        trees.fit(tree_inputs(train), train["yield"])
        values["extra_trees"] = trees.predict(tree_inputs(inputs))
    for mode in modes:
        params = best_for(selection, mode) if selection["scores"] else dict(chosen, encoder=mode)
        cfg = dict(config, model=dict(config["model"], **params))
        profiles = fit_profiles(train, role, fields, cfg["model"])
        task = role_task(profiles, train, training=True)
        model = train_model(task, cfg, profiles)
        diag = {}
        query = role_task(profiles, inputs, diagnostics=diag)
        output = predict(model, query, cfg)
        if full:
            raw = {k: v for k, v in query.items() if not k.startswith("profile")}
            values[mode + "_ndp"] = predict(model, raw, cfg)
            values[mode + "_ridge"] = diag["pooled"]
            values[mode + "_blend"] = output
        if mode == chosen["encoder"]:
            if params != chosen:
                raise ValueError("Selected hyperparameters changed")
            values["transfer"] = predictions[SEED] = output
            if full:
                values["cell"] = diag["cell"]
                values["selected_ndp"] = values[mode + "_ndp"]
                values["selected_ridge"] = diag["pooled"]
            model.save_checkpoint(folder / "model.ckpt", fold=identity, selected=chosen)
            saved = NeuralDiffusionProcess.load_from_checkpoint(folder / "model.ckpt").eval()
            np.testing.assert_allclose(predict(saved, saved.role_task(inputs), cfg), output,
                                       rtol=0, atol=1e-8)
            if full:
                # The selected model is fixed. Other seeds only measure sensitivity.
                for seed in range(SEED + 1, SEED + 5):
                    repeat_cfg = dict(cfg, seed=seed)
                    repeat = train_model(task, repeat_cfg, profiles)
                    predictions[seed] = predict(repeat, query, repeat_cfg)
    if full:
        graph_candidates = [s for s in selection["scores"] if s["encoder"] != "morgan"]
        if graph_candidates:
            neural = max(graph_candidates, key=lambda x: x["validation_r2"])
            values["learned_only_search"] = values[neural["encoder"] + "_blend"]
    # No outer yield is used to choose the representation, coefficients or seed.
    truth = test["yield"].to_numpy()
    pd.DataFrame(dict(row_id=test.row_id.to_numpy(), held=test[role].to_numpy(),
                      true_yield=truth, **values)).to_csv(folder / "predictions.csv", index=False)
    scores = [dict(**info, method=method, n_train=len(train), n_test=len(test),
                   **point_regression_metrics(100 * truth, 100 * y)) for method, y in values.items()]
    repeats = [dict(**info, seed=seed, **point_regression_metrics(100 * truth, 100 * y))
               for seed, y in predictions.items()]
    print(f"{name} R²={repeats[0]['r2']:.6f}", flush=True)
    return scores, repeats


def evaluate_stage(jobs, cfg, root, workers, full):
    frozen = json.loads((root / "frozen.json").read_text())
    evaluations, settings = [], []
    for job in jobs:
        name, ds, role, train, _ = job
        key = training_key(name, ds, role, train, cfg)
        result = json.loads((root / name / "selection.json").read_text())
        if key != result["training_key"] or frozen[name] != dict(key=key, **result["selected"]):
            raise ValueError(f"{name}: config, training rows or selection changed, rerun selection")
        if result["scores"]:
            groups = sorted(s for g in result["groups"] for s in g)
            if groups != sorted(train[role].unique()):
                raise ValueError(f"{name}: invalid inner groups")
            best = max(result["scores"], key=lambda x: x["validation_r2"])
            if any(best[k] != v for k, v in result["selected"].items()):
                raise ValueError(f"{name}: chosen candidate is not the inner validation winner")
            settings.append(dict(split=name, **best))
        else:
            settings.append(dict(split=name, **result["selected"], reason=result["reason"]))
        evaluations.append((job, cfg, root, full, result))
    pd.DataFrame(settings).to_csv(root / "selected.csv", index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate_fold, evaluations))
    metrics = pd.DataFrame([x for scores, _ in results for x in scores])
    runs = pd.DataFrame([x for _, repeats in results for x in repeats])
    metrics.to_csv(root / "metrics.csv", index=False)
    runs.to_csv(root / "sensitivity.csv", index=False)
    groups = ["dataset", "role"]
    by_split = metrics.pivot(index=groups + ["split"], columns="method", values="r2")
    by_role = by_split.groupby(level=groups).mean()
    if full:
        stats = runs.groupby(groups + ["seed"]).r2.mean().groupby(level=groups).agg(["mean", "std"])
        by_role = by_role.join(stats)
        by_split = by_split.join(runs.groupby(groups + ["split"]).r2.agg(["mean", "std"]))
    by_split.to_csv(root / "comparison.csv")
    by_role.to_csv(root / "role_comparison.csv")
    print(by_role.round(5).to_string())
    for label, names in [("Ahneman 13", NAMED_SPLITS),
                         ("Ahneman 10", set(NAMED_SPLITS) - {"Halide_Cl", "Nonpyridyl", "Plate2"})]:
        rows = by_split.loc[by_split.index.get_level_values("split").isin(names)]
        if len(rows) == len(names):
            print(f"{label} R²={rows.transfer.mean():.6f}")
    print(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--splits", nargs="+", help="Default: all 41 holdouts")
    parser.add_argument("--full", action="store_true", help="Ablations, controls and five training seeds")
    parser.add_argument("--phase", choices=["all", "select", "evaluate"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/yield_predict_ood.yaml")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    selected = set(args.splits or [])
    if selected == {"all"}:
        selected.clear()
    jobs = [f for f in folds(selected) if not selected or f[0] in selected]
    unknown = selected - {f[0] for f in jobs}
    if unknown or not jobs or args.workers < 1:
        parser.error(f"Check --workers and --splits. Unknown splits: {sorted(unknown)}")
    config = yaml.safe_load(args.config.read_text())
    if config["seed"] != SEED:
        raise ValueError(f"Reproduction requires seed {SEED}")
    experiment = "role_empirical" if "max_profile_weight" in config["model"] else "role_nested"
    root = local_path(args.output_dir or ROOT / "outputs/ablation" / experiment /
                      ("full" if args.full else "main"))
    if selected and not args.output_dir:
        root /= "subset"
    workers = min(args.workers, len(jobs))
    if args.phase != "evaluate":
        root.mkdir(exist_ok=True, parents=True)
        (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (root / "frozen.json").unlink(missing_ok=True)
        selection_stage(jobs, config, root, workers)
    if args.phase != "select":
        evaluate_stage(jobs, config, root, workers, args.full)


if __name__ == "__main__":
    main()
