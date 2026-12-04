"""Evaluate reaction condition recommendation on an offline HTE candidate grid.

Generation and projection receive only observed Context yields. Hidden yields
are opened by score_episode(), after every usable method has committed its
ranking. Reports compare recommended measured conditions at equal experiment budgets.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import textwrap
import warnings

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.util.bootstrap import configure_cuda_from_cli

if __name__ == "__main__":
    configure_cuda_from_cli("evaluation", "configs/ndp_joint.yaml")

import numpy as np
import pandas as pd
import torch

from src.workflow import configuration, load_run, local_path
from src.data.dataset import resolve_dataset_config
from src.models.model import NeuralDiffusionProcess
from src.util.utils import seed_everything


METHODS = ("Random", "CDNP-Joint", "Oracle")
FIGURE_NAMES = (
    "mean_yield_comparison", "success_rate_comparison", "hit_at_k", "best_yield_at_k",
    "context_ablation", "target_yield_control", "generation_quality",
)
REPORT_TABLES = (
    "candidate_pool.csv", "episodes.csv", "contexts.csv", "generated_candidates.csv",
    "recommendations.csv", "metrics_by_episode.csv", "metrics_by_task.csv",
    "metrics_summary.csv", "random_repeat_statistics.csv",
)
METRICS = (
    "mean_yield", "budget_mean_yield", "success_rate", "conditional_success_rate",
    "hit_at_k", "best_yield_at_k", "best_measured_yield", "yield_improvement",
    "conditional_yield_improvement", "validity", "uniqueness", "coverage",
    "match_ratio", "unmatched_ratio", "unique_match_ratio", "effective_count",
    "budget_fulfillment", "recommendation_coverage", "proposal_count",
)


@dataclass(frozen=True)
class Settings:
    context_percentages: tuple = (0.0, 2.5, 5.0, 10.0)
    budgets: tuple = (1, 3, 5, 10, 20)
    target_yields: tuple = (0.2, 0.5, 0.8, 0.95)
    threshold: float = 0.8
    num_samples: int = 256
    sampling_steps: int = 20
    seed: int = 2025
    context_repeats: int = 3
    random_repeats: int = 100
    bootstrap_repeats: int = 2000
    match_tolerance: float = 0.25
    low_coverage: float = 0.1
    plot_k: int = 10

    def validate(self):
        for name in ("num_samples", "sampling_steps", "context_repeats", "random_repeats", "bootstrap_repeats"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.sampling_steps < 2 or self.random_repeats < 2:
            raise ValueError("sampling_steps and random_repeats must be at least 2")
        if not self.budgets or any(k < 1 for k in self.budgets) or len(set(self.budgets)) != len(self.budgets):
            raise ValueError("budgets must be distinct positive integers")
        if self.num_samples < max(self.budgets):
            raise ValueError("num_samples must be >= max(budgets), including in smoke tests")
        if self.plot_k not in self.budgets:
            raise ValueError("plot_k must be one of budgets")
        if (not self.context_percentages or len(set(self.context_percentages)) != len(self.context_percentages)
                or any(not math.isfinite(p) or not 0 <= p < 100 for p in self.context_percentages)):
            raise ValueError("context_percentages must be distinct percentages in [0,100)")
        if (len(set(self.target_yields)) != len(self.target_yields)
                or any(not math.isfinite(y) or not 0 <= y <= 1 for y in self.target_yields)):
            raise ValueError("target_yields must be distinct fractions in [0,1]")
        if not math.isfinite(self.match_tolerance) or self.match_tolerance < 0:
            raise ValueError("match_tolerance must be finite and nonnegative")
        if not 0 < self.threshold <= 1 or not 0 <= self.low_coverage <= 1 or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid threshold, low_coverage or seed")


def stable_seed(seed, *parts):
    return int(hashlib.sha256(json.dumps([seed, *parts]).encode()).hexdigest()[:8], 16)


def json_safe(value):
    """Strict JSON: an undefined metric is null, never a nonstandard NaN token."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(value, path):
    Path(path).write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def slice_task(task, indices):
    """Subset aligned fields while retaining the project's task schema."""
    n = len(task["row_id"])
    result = {}
    for key, value in task.items():
        if key == "categorical":
            result[key] = {name: values[indices] for name, values in value.items()}
        elif isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == n and not (key == "rxnfp" and value.ndim == 1):
            result[key] = value[indices]
        elif isinstance(value, list) and len(value) == n:
            result[key] = [value[i] for i in indices]
        else:
            result[key] = value
    return result


def reaction_tasks(tasks):
    """A recommendation task always has one fixed reaction core, even in row splits."""
    groups = {}
    for task in tasks:
        cores = task.get("reaction_cores")
        if cores is None:
            if not task.get("reaction_core"):
                raise ValueError("Task lacks reaction_cores; cannot establish a fixed reaction system")
            cores = [task["reaction_core"]] * len(task["row_id"])
        for core in sorted(set(cores)):
            indices = [i for i, c in enumerate(cores) if c == core]
            groups.setdefault(core, []).append(slice_task(task, indices))
    result = []
    for core, pieces in sorted(groups.items()):
        task = {"task_id": "reaction_" + hashlib.sha256(core.encode()).hexdigest()[:12],
                "task_label": core, "reaction_core": core,
                "parent_task_ids": sorted({p["task_id"] for p in pieces})}
        for name in ("continuous", "y", "row_id"):
            task[name] = torch.cat([p[name] for p in pieces])
        task["categorical"] = {name: torch.cat([p["categorical"][name] for p in pieces])
                               for name in pieces[0]["categorical"]}
        task["rxnfp"] = torch.cat([p["rxnfp"].expand(len(p["row_id"]), -1)
                                   if p["rxnfp"].ndim == 1 else p["rxnfp"] for p in pieces])
        order = torch.argsort(task["row_id"])
        task = slice_task(task, order.tolist())
        if len(set(task["row_id"].tolist())) != len(task["row_id"]):
            raise ValueError("Duplicate source row IDs within a reaction task")
        if not torch.allclose(task["rxnfp"], task["rxnfp"][:1].expand_as(task["rxnfp"]), atol=1e-6, rtol=1e-5):
            raise ValueError("A fixed reaction core has different fingerprints; possible condition leakage")
        result.append(task)
    return result


@lru_cache(maxsize=1)
def chemical_name_aliases():
    """Local, structure-checked names for the Ahneman reactants; no network lookup."""
    from rdkit import Chem
    names = {"Cc1ccc(N)cc1": "4-Methylaniline"}
    for atom, prefix in (("Cl", "Chloro"), ("Br", "Bromo"), ("I", "Iodo")):
        names.update({
            f"{atom}c1ccc(C(F)(F)F)cc1": f"1-{prefix.lower()}-4-(trifluoromethyl)benzene",
            f"{atom}c1ccc(CC)cc1": f"1-{prefix.lower()}-4-ethylbenzene",
            f"{atom}c1ccc(OC)cc1": f"4-{prefix.lower()}anisole",
            f"{atom}c1ccccn1": f"2-{prefix.lower()}pyridine",
            f"{atom}c1cccnc1": f"3-{prefix.lower()}pyridine",
        })
    return {Chem.MolToSmiles(Chem.MolFromSmiles(smiles)): name for smiles, name in names.items()}


def readable_chemical(value):
    """Use an existing name, a local chemical alias, or the literal structure."""
    value = str(value).strip()
    aliases = chemical_name_aliases()
    if value in aliases:
        return aliases[value]
    for name in aliases.values():
        if value.casefold() == name.casefold():
            return name
    if any(character in value for character in "()[]=#@") or ("1" in value and "c" in value):
        from rdkit import Chem, rdBase
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(value)
        if molecule is not None:
            return aliases.get(Chem.MolToSmiles(molecule), value)
    return value


def reaction_task_name(core, rows=None, task_fields=()):
    """Name the fixed reactants and any fixed task-defining condition.

    Varying ligands/additives must not be presented as the identity of an
    entire reaction task. Unknown structures are retained, never named by guess.
    """
    reactants = []
    if rows is not None:
        for field in ("electrophile", "nucleophile", "alcohol", "sulfonyl_fluoride"):
            if field in rows:
                values = rows[field].dropna().astype(str).unique()
                if len(values) == 1:
                    reactants.append(readable_chemical(values[0]))
    if not reactants:
        lhs = str(core).split(">", 1)[0]
        reactants = [readable_chemical(part) for part in lhs.split(".") if part]
    name = " + ".join(sorted(set(reactants), key=str.casefold))
    if rows is not None:
        for field in task_fields:
            if field in {"ligand", "base", "additive", "solvent", "catalyst", "reagent"} and field in rows:
                values = rows[field].dropna().astype(str).unique()
                if len(values) == 1:
                    name += f"; {field.capitalize()}: {readable_chemical(values[0])}"
    return name or "Reaction (name unavailable)"


def load_task_name_overrides(path):
    if path is None:
        return {}
    values = json.loads(Path(path).read_text())
    if not isinstance(values, dict) or any(not isinstance(v, str) or not v.strip() for v in values.values()):
        raise ValueError("--task-names must be a JSON object mapping task IDs to nonempty chemical task names")
    return values


def annotate_task_names(tasks, raw_rows, task_fields, overrides=None):
    overrides = overrides or {}
    unknown = set(overrides) - {task["task_id"] for task in tasks}
    if unknown:
        raise ValueError(f"Task-name overrides contain unknown task IDs: {sorted(unknown)}")
    for task in tasks:
        rows = raw_rows.loc[task["row_id"].tolist()]
        task["task_name"] = overrides.get(task["task_id"]) or reaction_task_name(task["reaction_core"], rows, task_fields)
    return tasks


def build_pool(task, preprocessing, raw_rows):
    """Build condition identities from raw values, never from possibly aliased OOV IDs.

    This function deliberately does not access task['y'] or raw yield columns.
    Replicate measurements of one condition share one experiment identity.
    """
    names = list(preprocessing["vocabs"])
    continuous = preprocessing["continuous_columns"]
    groups = {}
    for i, row_id in enumerate(task["row_id"].tolist()):
        raw = raw_rows.loc[row_id]
        cats = [str(raw[n]) for n in names]
        values = [float(raw[n]) for n in continuous]
        if not np.isfinite(values).all():
            raise ValueError(f"Missing/nonfinite measured continuous condition in row {row_id}; cannot certify a grid match")
        key = json.dumps([cats, values], ensure_ascii=False)
        if key not in groups:
            record = {"condition_id": hashlib.sha256(key.encode()).hexdigest()[:16],
                      "task_indices": [], "row_ids": [], **dict(zip(names, cats)), **dict(zip(continuous, values))}
            for name, value in zip(continuous, values):
                stats = preprocessing["continuous_stats"][name]
                record[f"z_{name}"] = (value - stats["mean"]) / stats["std"]
            groups[key] = record
        groups[key]["task_indices"].append(i)
        groups[key]["row_ids"].append(row_id)
    return pd.DataFrame(groups.values()).reset_index(drop=True)


def observed_task(task, pool, context_positions, device):
    """A compact Context-only model input plus one dummy query row.

    No hidden condition or yield tensor is copied to the inference device.
    The NaN query yield also makes accidental query-label use fail visibly.
    Context uses the first source-row replicate; all replicates are excluded
    from the unseen pool. Replicate averaging occurs only during scoring.
    """
    rows = [pool.iloc[i].task_indices[0] for i in context_positions]
    core = task["rxnfp"][:1]
    compact = {
        "rxnfp": torch.cat([core, task["rxnfp"][rows]]).to(device),
        "continuous": torch.cat([torch.zeros_like(task["continuous"][:1]), task["continuous"][rows]]).to(device),
        "categorical": {name: torch.cat([torch.zeros_like(v[:1]), v[rows]]).to(device)
                        for name, v in task["categorical"].items()},
        "y": torch.cat([torch.full_like(task["y"][:1], float("nan")), task["y"][rows]]).to(device),
    }
    return compact, torch.arange(1, len(rows) + 1, device=device)


def decode_generated(generated, preprocessing):
    """Invert the checkpoint vocabularies and training-set standardization."""
    xs = generated["continuous"].detach().cpu().numpy()[:, 0]
    ys = generated["y"].detach().cpu().numpy()[:, 0]
    categorical = {n: v.detach().cpu().numpy()[:, 0] for n, v in generated["categorical"].items()}
    inverse = {n: {int(v): k for k, v in vocab.items()} for n, vocab in preprocessing["vocabs"].items()}
    rows = []
    for i in range(len(ys)):
        row = {"sample_id": i, "sampled_yield": float(ys[i]), "valid": True}
        for name, ids in categorical.items():
            cid = int(ids[i])
            value = inverse[name].get(cid)
            row[f"id_{name}"] = cid
            row[name] = value
            # __NONE__ is permitted only when it was an actual training value.
            allowed = preprocessing.get("allowed_category_ids", {}).get(name, list(inverse[name]))
            row["valid"] &= value is not None and cid in allowed
        row["projectable"] = bool(row["valid"])
        for j, name in enumerate(preprocessing["continuous_columns"]):
            stats = preprocessing["continuous_stats"][name]
            z = float(xs[i, j])
            value = z * stats["std"] + stats["mean"]
            row[f"z_{name}"] = z
            row[name] = value
            row["projectable"] &= math.isfinite(value)
            row["valid"] &= math.isfinite(value) and stats["min"] - 1e-6 <= value <= stats["max"] + 1e-6
        row["valid"] = bool(row["valid"])
        rows.append(row)
    return pd.DataFrame(rows)


def project_candidates(proposals, pool, preprocessing, tolerance, *, rank_by_yield):
    """Exact categorical match, then nearest standardized RMS distance <= tolerance.

    Pool must contain only unobserved conditions. Ties follow condition ID,
    independent of labels. Several proposals can hit one condition; retain the
    first in the committed model ranking without redirecting duplicates.
    """
    frame = proposals.copy()
    names = list(preprocessing["vocabs"])
    zcols = [f"z_{name}" for name in preprocessing["continuous_columns"]]
    ordered_pool = pool.sort_values("condition_id", kind="stable")
    buckets = {}
    for key, group in ordered_pool.groupby(names[0] if len(names) == 1 else names, sort=False) if names else [((), ordered_pool)]:
        key = (key,) if len(names) == 1 else tuple(key)
        buckets[key] = group
    frame["matched_condition_id"] = None
    frame["distance"] = np.nan
    frame["match_status"] = "invalid"
    frame["selected_rank"] = np.nan
    for i, row in frame.iterrows():
        # A finite off-support proposal can project onto a measured grid point.
        # This matters especially when a continuous training field is constant:
        # a tiny denoising error must not defeat the configured match tolerance.
        if not row.get("projectable", row["valid"]):
            continue
        bucket = buckets.get(tuple(row[n] for n in names))
        if bucket is None or bucket.empty:
            frame.at[i, "match_status"] = "no_category_match"
            continue
        distances = (np.sqrt(np.mean((bucket[zcols].to_numpy(float) - row[zcols].to_numpy(float)) ** 2, axis=1))
                     if zcols else np.zeros(len(bucket)))
        j = int(np.argmin(distances))
        frame.at[i, "distance"] = float(distances[j])
        if distances[j] > tolerance + 1e-12:
            frame.at[i, "match_status"] = "outside_tolerance"
            continue
        frame.at[i, "matched_condition_id"] = bucket.iloc[j].condition_id
        frame.at[i, "match_status"] = "matched"
    order = (frame.sort_values(["sampled_yield", "sample_id"], ascending=[False, True], kind="stable").index
             if rank_by_yield else frame.sort_values("sample_id", kind="stable").index)
    selected, seen = [], set()
    for i in order:
        cid = frame.at[i, "matched_condition_id"]
        if cid is None:
            continue
        if cid in seen:
            frame.at[i, "match_status"] = "duplicate_match"
        else:
            seen.add(cid)
            selected.append(cid)
            frame.at[i, "selected_rank"] = len(selected)
    valid = frame[frame.valid]
    fields = names + zcols
    unique = len(valid[fields].round(6).drop_duplicates()) if fields else int(len(valid) > 0)
    matched = frame.matched_condition_id.notna().sum()
    quality = dict(proposal_count=len(frame), validity=float(frame.valid.mean()),
                   uniqueness=unique / len(valid) if len(valid) else 0.0,
                   coverage=len(selected) / len(pool) if len(pool) else 0.0,
                   match_ratio=matched / len(frame), unmatched_ratio=1 - matched / len(frame),
                   unique_match_ratio=len(selected) / len(frame))
    return selected, frame, quality


@torch.no_grad()
def recommend_episode(model, task, pool, context_positions, settings, episode_seed):
    """Commit rankings using only Context labels, model samples, and pool x."""
    unseen = pool.drop(index=context_positions).reset_index(drop=True)
    compact, ci = observed_task(task, pool, context_positions, model.device)
    recommendations, audits = [], []
    for target in (None, *settings.target_yields):
        # Common random numbers across targets; a clamped yield never ranks x.
        seed_everything(stable_seed(episode_seed, "generation"))
        generated = model.generate_task(compact, ci, 0, num_samples=settings.num_samples,
                                        target_y=target, sampling_steps=settings.sampling_steps)
        decoded = decode_generated(generated, model.preprocessing)
        ranking, audit, quality = project_candidates(decoded, unseen, model.preprocessing,
                                                     settings.match_tolerance, rank_by_yield=target is None)
        variant = "joint" if target is None else "target_control"
        recommendations.append(dict(method="CDNP-Joint", variant=variant, target_y=target,
                                    random_repeat=-1, ranking=ranking, quality=quality))
        audits.append(audit.assign(variant=variant, target_y=target,
                                  ranking_rule="sampled_yield_descending" if target is None else "generation_order"))
    for r in range(settings.random_repeats):
        rng = np.random.default_rng(stable_seed(episode_seed, "random", r))
        ranking = rng.permutation(unseen.condition_id.to_numpy()).tolist()[:settings.num_samples]
        recommendations.append(dict(method="Random", variant="joint", target_y=None, random_repeat=r,
                                    ranking=ranking, quality=baseline_quality(ranking, unseen, model.preprocessing)))
    return unseen, recommendations, pd.DataFrame.from_records([
        record for audit in audits for record in audit.to_dict("records")])


def baseline_quality(ranking, pool, preprocessing=None):
    valid_count = len(ranking)
    if preprocessing is not None and ranking:
        selected = pool.set_index("condition_id").loc[ranking]
        valid = np.ones(len(selected), dtype=bool)
        for name, vocab in preprocessing["vocabs"].items():
            allowed = preprocessing.get("allowed_category_ids", {}).get(name, list(vocab.values()))
            valid &= selected[name].map(vocab).isin(allowed).to_numpy()
        for name in preprocessing["continuous_columns"]:
            stats = preprocessing["continuous_stats"][name]
            values = selected[name].to_numpy(float)
            valid &= np.isfinite(values) & (values >= stats["min"] - 1e-6) & (values <= stats["max"] + 1e-6)
        valid_count = int(valid.sum())
    return dict(proposal_count=len(ranking), validity=valid_count / len(ranking) if ranking else 0.0,
                uniqueness=1.0 if valid_count else 0.0, coverage=len(ranking) / len(pool) if len(pool) else 0.0,
                match_ratio=1.0 if ranking else 0.0, unmatched_ratio=0.0 if ranking else 1.0,
                unique_match_ratio=1.0 if ranking else 0.0)


def measured_truth(task, pool):
    """Evaluation-only labels: average replicate measurements, without choosing the best."""
    truth = {}
    for row in pool.itertuples():
        yields = task["y"][row.task_indices].detach().cpu().numpy().reshape(-1)
        if not np.isfinite(yields).all() or (yields < 0).any() or (yields > 1).any():
            raise ValueError("Measured yields must be finite fractions in [0,1]")
        truth[row.condition_id] = float(yields.mean())
    return truth


def budget_metrics(ranking, truth, k, threshold):
    selected = ranking[:k]
    if len(set(selected)) != len(selected) or any(cid not in truth for cid in selected):
        raise ValueError("Recommendations must be unique, measured candidates in the unseen pool")
    y = np.asarray([truth[cid] for cid in selected], dtype=float)
    hits = int((y >= threshold).sum())
    return dict(effective_count=len(y), budget_fulfillment=len(y) / k,
                mean_yield=float(y.mean()) if len(y) else np.nan,
                budget_mean_yield=float(y.sum()) / k,
                success_rate=hits / k,
                conditional_success_rate=hits / len(y) if len(y) else np.nan,
                hit_at_k=float(hits > 0),
                best_yield_at_k=float(y.max()) if len(y) else 0.0,
                best_measured_yield=float(y.max()) if len(y) else np.nan)


def score_episode(recommendations, unseen, truth, settings, info, preprocessing=None):
    """Open labels after selection; Oracle lives exclusively in this stage."""
    truth = {cid: truth[cid] for cid in unseen.condition_id}
    oracle = sorted(truth, key=lambda cid: (-truth[cid], cid))[:settings.num_samples]
    recommendations = [*recommendations, dict(method="Oracle", variant="joint", target_y=None,
                                              random_repeat=-1, ranking=oracle, quality=baseline_quality(oracle, unseen, preprocessing))]
    rows, candidates = [], []
    for recommendation in recommendations:
        metadata = {key: value for key, value in recommendation.items() if key not in {"ranking", "quality"}}
        for rank in range(1, max(settings.budgets) + 1):
            cid = recommendation["ranking"][rank - 1] if rank <= len(recommendation["ranking"]) else None
            candidates.append({**info, **metadata, "rank": rank, "condition_id": cid,
                               "status": "measured" if cid is not None else "unfilled_budget_slot",
                               "measured_yield": truth[cid] if cid is not None else np.nan})
        for k in settings.budgets:
            metrics = budget_metrics(recommendation["ranking"], truth, k, settings.threshold)
            rows.append({**info, **metadata, "k": k, "pool_size": len(unseen),
                         "pool_smaller_than_k": len(unseen) < k,
                         **recommendation["quality"], **metrics,
                         "recommendation_coverage": metrics["effective_count"] / len(unseen) if len(unseen) else 0.0})
    frame = pd.DataFrame(rows)
    random = frame[frame.method == "Random"].groupby("k")[["budget_mean_yield", "mean_yield"]].mean()
    frame["yield_improvement"] = frame.budget_mean_yield - frame.k.map(random.budget_mean_yield)
    frame["conditional_yield_improvement"] = frame.mean_yield - frame.k.map(random.mean_yield)
    return frame, pd.DataFrame(candidates)


def aggregate_results(per_episode, settings):
    """Summarize each reaction independently; never average across task IDs.

    Random draws are first averaged within a Context/generation repeat. These
    repeat means then receive equal weights. Bootstrap whole repeats within
    each task, sharing indices across methods to preserve the paired baseline.
    This CI describes evaluation randomness for a fixed reaction, not unseen-
    reaction generalization. One repeat cannot define a repeat-bootstrap CI.
    """
    keys = ["task_id", "context_percentage", "method", "variant", "target_y", "k"]
    grouped = per_episode.groupby(keys, dropna=False, sort=True)
    episodes = per_episode.groupby(keys + ["context_repeat"], dropna=False, sort=True)[list(METRICS)].mean().reset_index()
    episode_groups = episodes.groupby(keys, dropna=False, sort=True)
    tasks = episode_groups[list(METRICS)].mean().reset_index()
    counts = grouped[list(METRICS)].count().add_suffix("_n_evaluations").reset_index()
    tasks = tasks.merge(counts, on=keys)
    tasks = tasks.merge(grouped.size().rename("n_evaluations").reset_index(), on=keys)
    tasks = tasks.merge(episode_groups.size().rename("n_repeats").reset_index(), on=keys)
    labels = (per_episode.groupby("task_id").task_label.first().to_dict()
              if "task_label" in per_episode else {})
    names = (per_episode.groupby("task_id").task_name.first().to_dict()
             if "task_name" in per_episode else labels)
    tasks["task_label"] = tasks.task_id.map(lambda task_id: labels.get(task_id, task_id))
    tasks["task_name"] = tasks.task_id.map(lambda task_id: names.get(task_id, task_id))
    random = per_episode[per_episode.method == "Random"]
    random_keys = ["task_id", "context_percentage", "context_repeat", "k"]
    mc = random.groupby(random_keys)[list(METRICS)].agg(["mean", "std"])
    mc.columns = ["_".join(c) for c in mc.columns]
    mc = mc.reset_index()
    mc["task_name"] = mc.task_id.map(lambda task_id: names.get(task_id, task_id))
    rows = []
    for (task_id, percentage, k), cell in episodes.groupby(["task_id", "context_percentage", "k"]):
        repeats = sorted(cell.context_repeat.unique())
        rng = np.random.default_rng(stable_seed(settings.seed, "within_task_bootstrap", task_id, float(percentage), int(k)))
        draws = rng.integers(0, len(repeats), (settings.bootstrap_repeats, len(repeats)))
        for (method, variant, target), group in cell.groupby(["method", "variant", "target_y"], dropna=False):
            group = group.set_index("context_repeat").reindex(repeats)
            raw = per_episode[(per_episode.task_id == task_id) & (per_episode.context_percentage == percentage)
                              & (per_episode.k == k) & (per_episode.method == method) & (per_episode.variant == variant)]
            raw = raw[raw.target_y.isna()] if pd.isna(target) else raw[raw.target_y == target]
            for metric in METRICS:
                values = group[metric].to_numpy(float)
                finite = np.isfinite(values)
                defined = int(finite.sum())
                mean = float(values[finite].mean()) if defined else np.nan
                low = high = np.nan
                if defined >= 2:
                    sampled = values[draws]
                    denominator = np.isfinite(sampled).sum(axis=1)
                    boot = np.divide(np.nansum(sampled, axis=1), denominator,
                                     out=np.full(len(draws), np.nan), where=denominator > 0)
                    low, high = np.nanquantile(boot, [0.025, 0.975])
                random_sd = np.nan
                if method == "Random":
                    subset = mc[(mc.task_id == task_id) & (mc.context_percentage == percentage) & (mc.k == k)]
                    random_sd = float(np.sqrt(np.nanmean(subset[f"{metric}_std"].to_numpy(float) ** 2))) if subset[f"{metric}_std"].notna().any() else np.nan
                rows.append(dict(task_id=task_id, task_label=labels.get(task_id, task_id),
                                 task_name=names.get(task_id, task_id),
                                 context_percentage=percentage, method=method, variant=variant,
                                 target_y=target, k=k, metric=metric, mean=mean, ci_low=low, ci_high=high,
                                 repeat_std=float(values[finite].std(ddof=1)) if defined >= 2 else np.nan,
                                 random_repeat_std=random_sd, n_tasks_total=1, n_tasks_defined=int(defined > 0),
                                 n_repeats_total=len(repeats), n_repeats_defined=defined,
                                 n_evaluations_defined=int(raw[metric].notna().sum()),
                                 n_evaluations_total=len(raw),
                                 ci_method="within_task_repeat_percentile_bootstrap" if defined >= 2 else "undefined_insufficient_repeats"))
    return tasks, pd.DataFrame(rows), mc


def task_columns(summary):
    """One deterministic column per task, ordered by its readable chemical name."""
    columns = []
    for task_id, group in summary.groupby("task_id", sort=True):
        name = group.task_name.iloc[0] if "task_name" in group else reaction_task_name(group.task_label.iloc[0])
        columns.append((task_id, name))
    return sorted(columns, key=lambda item: (item[1].casefold(), item[0]))


def write_reports(summary, output, settings, metadata=None):
    """Save every task's records together, with names instead of per-task folders."""
    output = Path(output)
    names = dict(task_columns(summary))
    for name in REPORT_TABLES:
        # Preserve category strings such as "NA" and the exact saved numeric text.
        frame = pd.read_csv(output / name, dtype=str, keep_default_na=False)
        if "task_id" not in frame:
            raise ValueError(f"Task identity is missing from {name}")
        frame["task_name"] = frame.task_id.map(names)
        frame = frame[["task_name", *[column for column in frame if column != "task_name"]]]
        frame.to_csv(output / name, index=False)
    index = [dict(task_id=task_id, task_name=name,
                  task_label=summary[summary.task_id == task_id].task_label.iloc[0],
                  figure_column=column, output_dir=".")
             for column, (task_id, name) in enumerate(task_columns(summary), 1)]
    pd.DataFrame(index).to_csv(output / "task_index.csv", index=False)
    configuration = {**(metadata or {}), "settings": asdict(settings), "report_scope": "per_task",
                     "report_layout": "flat_task_columns", "task_names": names,
                     "task_output_directories": {task_id: "." for task_id in names},
                     "figure_task_order": [task_id for task_id, _ in task_columns(summary)]}
    write_json(configuration, output / "evaluation_config.json")
    return configuration


def archive_previous_task_folders(output):
    """Preserve the old directory layout beside, rather than inside, the active report."""
    output = Path(output)
    previous = output / "tasks"
    if not previous.is_dir():
        return []
    destination = output.with_name(output.name + "_previous_task_reports")
    index = 1
    while destination.exists():
        destination = output.with_name(output.name + f"_previous_task_reports_{index}")
        index += 1
    previous.rename(destination)
    return [f"Earlier task subdirectories were preserved at {destination}; current tables and figures share {output}."]


def refresh_reports(output, overrides=None):
    """Restyle cached task statistics without regenerating samples or changing numbers."""
    output = Path(output)
    metadata = json.loads((output / "evaluation_config.json").read_text())
    if metadata.get("status") != "complete":
        raise ValueError("--replot requires a completed evaluation; finish the original run before refreshing reports")
    settings = Settings(**metadata["settings"])
    settings.validate()
    summary = pd.read_csv(output / "metrics_summary.csv", float_precision="round_trip")
    if "task_id" not in summary:
        raise ValueError("Cached summary lacks separate task statistics; rerun src.reaction_condition_recommendation before using --replot")
    pool = pd.read_csv(output / "candidate_pool.csv", keep_default_na=False)
    overrides = overrides or {}
    unknown = set(overrides) - set(summary.task_id)
    if unknown:
        raise ValueError(f"Task-name overrides contain unknown task IDs: {sorted(unknown)}")
    fields = metadata.get("resolved_config", {}).get("data", {}).get("task_fields", [])
    names = {}
    for task_id, group in summary.groupby("task_id"):
        names[task_id] = overrides.get(task_id) or metadata.get("task_names", {}).get(task_id) or reaction_task_name(
            group.task_label.iloc[0], pool[pool.task_id == task_id], fields)
    summary["task_name"] = summary.task_id.map(names)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    metadata["report_regenerated_from_cached_results"] = True
    metadata.setdefault("warnings", []).extend(make_plots(summary, output, settings))
    write_reports(summary, output, settings, metadata)
    (output / "limitations.txt").write_text("\n".join(metadata.get("limitations", []) + metadata.get("warnings", [])) + "\n")
    print(f"Updated named task columns and shared output files in {output}; no samples regenerated.")


def validate_preprocessing(model):
    pp = model.preprocessing
    if not pp or list(pp.get("vocabs", {})) != model.names:
        raise ValueError("Checkpoint lacks ordered categorical preprocessing for condition restoration")
    if len(pp.get("continuous_columns", [])) != model.continuous_dim:
        raise ValueError("Checkpoint lacks continuous condition names")
    if not model.names and not model.continuous_dim:
        raise ValueError("No condition variables: condition generation cannot be evaluated")
    for name in pp["continuous_columns"]:
        stats = pp.get("continuous_stats", {}).get(name, {})
        if any(not math.isfinite(float(stats.get(k, float("nan")))) for k in ("mean", "std", "min", "max")) or stats["std"] <= 0:
            raise ValueError(f"Checkpoint lacks valid restoration/bounds statistics for {name}")


def validate_checkpoint_config(payload, config):
    """A different split seed/definition would silently put training data in test."""
    saved = payload.get("config")
    if not saved:
        return False
    saved = resolve_dataset_config(saved)
    changed = []
    if saved.get("seed") != config.get("seed"):
        changed.append("seed (data split seed)")
    for key in ("dataset", "split_method", "random_split_ratios", "ood_type", "ood_tag", "ood_values",
                "task_fields", "min_task_size", "predefined_split",
                "columns", "sheet_name", "processor", "task_core_strategy"):
        if saved["data"].get(key) != config["data"].get(key):
            changed.append(f"data.{key}")
    for key in ("raw_data", "processed_data", "predefined_split_files"):
        if saved["paths"].get(key) != config["paths"].get(key):
            changed.append(f"paths.{key}")
    if changed:
        raise ValueError("Evaluation config differs from checkpoint training data/split: " + ", ".join(changed) +
                         ". Use the training run's saved config; --seed controls evaluation RNG independently.")
    return True


def audit_split(data, preprocessing):
    summary = data.summary()
    ood = data.config["data"]["split_method"] == "ood"
    for key in (("train_test_overlap_rows",) if ood else ("train_test_overlap_rows", "validation_test_overlap_rows")):
        if summary.get(key, 0):
            raise ValueError(f"Data isolation failed: {key}={summary[key]}")
    raw = data.frame.set_index("source_row", verify_integrity=True)
    tasks = {split: reaction_tasks(data.tasks[split]) for split in ("train", "val", "test")}
    identities = {}
    for split, items in tasks.items():
        identities[split] = {(t["task_id"], cid) for t in items for cid in build_pool(t, preprocessing, raw).condition_id}
    for split in (("train",) if ood else ("train", "val")):
        overlap = identities[split] & identities["test"]
        if overlap:
            raise ValueError(f"Data isolation failed: {len(overlap)} identical reaction/condition identities in {split} and test (possibly replicates)")
    return tasks["test"], raw, {**summary, "train_test_condition_overlap": 0,
                               "validation_test_condition_overlap": len(identities["val"] & identities["test"]),
                               "test_reaction_systems": len(tasks["test"]),
                               "train_test_reaction_overlap": len({t["task_id"] for t in tasks["train"]} & {t["task_id"] for t in tasks["test"]})}


def run_evaluation(model, tasks, raw_rows, output, settings):
    settings.validate()
    validate_preprocessing(model)
    if model.mode != "joint":
        raise ValueError("Reaction condition recommendation requires diffusion.mode=joint")
    if settings.sampling_steps > model.diffusion.steps:
        raise ValueError(f"sampling_steps exceeds checkpoint diffusion steps ({model.diffusion.steps})")
    if not tasks:
        raise ValueError("No HTE test reaction tasks available")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metric_frames, candidate_frames, pool_frames, context_rows, episode_rows = [], [], [], [], []
    notices = []
    audit_path = output / "generated_candidates.csv"
    first_audit = True
    for task in tasks:
        pool = build_pool(task, model.preprocessing, raw_rows)
        if len(pool) < 2:
            notices.append(f"{task['task_id']}: only {len(pool)} unique condition(s); some requested budgets cannot be filled.")
        for repeat in range(settings.context_repeats):
            ctx_seed = stable_seed(settings.seed, task["task_id"], repeat, "context")
            permutation = np.random.default_rng(ctx_seed).permutation(len(pool))
            for percentage in settings.context_percentages:
                count = min(max(1, round(len(pool) * percentage / 100)), len(pool) - 1) if percentage > 0 else 0
                positions = permutation[:count].tolist()
                episode_seed = stable_seed(settings.seed, task["task_id"], repeat, float(percentage))
                info = dict(task_id=task["task_id"], task_label=task["task_label"], context_percentage=percentage,
                            task_name=task.get("task_name", task["task_label"]),
                            context_repeat=repeat, context_seed=ctx_seed, generation_seed=stable_seed(episode_seed, "generation"),
                            context_count=count, actual_context_percentage=100 * count / len(pool),
                            context_replicate_rows_excluded=sum(len(pool.iloc[i].row_ids) for i in positions))
                print(f"{task['task_id']} Context={percentage:g}% ({count}/{len(pool)}), repeat={repeat + 1}/{settings.context_repeats}", flush=True)
                unseen, recommendations, audit = recommend_episode(model, task, pool, positions, settings, episode_seed)
                for name, value in info.items():
                    audit[name] = value
                audit.to_csv(audit_path, index=False, mode="w" if first_audit else "a", header=first_audit)
                first_audit = False
                # Every ranking above is now fixed. Only scoring opens hidden labels.
                truth = measured_truth(task, pool)
                metrics, candidates = score_episode(recommendations, unseen, truth, settings, info, model.preprocessing)
                metric_frames.append(metrics)
                candidate_frames.append(candidates)
                episode_rows.append({**info, "pool_size": len(unseen),
                                     "context_condition_ids": json.dumps(pool.iloc[positions].condition_id.tolist()),
                                     "candidate_condition_ids": json.dumps(unseen.condition_id.tolist())})
                for i in positions:
                    row = pool.iloc[i]
                    source_index = row.task_indices[0]
                    context_rows.append({**info, "condition_id": row.condition_id,
                                         "observed_row_id": row.row_ids[0], "excluded_replicate_row_ids": json.dumps(row.row_ids),
                                         "observed_yield": float(task["y"][source_index, 0])})
                joint = metrics[(metrics.method == "CDNP-Joint") & (metrics.k == max(settings.budgets))]
                for row in joint.itertuples():
                    if row.coverage < settings.low_coverage or row.effective_count < row.k:
                        notices.append(f"{task['task_id']} Context={percentage:g}% repeat={repeat} {row.variant} target={row.target_y}: "
                                       f"coverage={row.coverage:.1%}, matched={row.effective_count}/{row.k}, match_ratio={row.match_ratio:.1%}.")
        exported = pool.drop(columns="task_indices").copy()
        exported["row_ids"] = exported.row_ids.map(json.dumps)
        exported["replicate_count"] = pool.row_ids.map(len)
        exported["measured_yield"] = pool.condition_id.map(measured_truth(task, pool))
        pool_frames.append(exported.assign(task_id=task["task_id"], task_label=task["task_label"],
                                           task_name=task.get("task_name", task["task_label"])))
    per_episode = pd.concat(metric_frames, ignore_index=True)
    task_metrics, summary, random_stats = aggregate_results(per_episode, settings)
    pd.concat(candidate_frames, ignore_index=True).to_csv(output / "recommendations.csv", index=False)
    pd.concat(pool_frames, ignore_index=True).to_csv(output / "candidate_pool.csv", index=False)
    contexts = pd.DataFrame(context_rows) if context_rows else pd.DataFrame(columns=[
        "task_id", "context_percentage", "context_repeat", "condition_id", "observed_row_id", "observed_yield"])
    contexts.to_csv(output / "contexts.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(output / "episodes.csv", index=False)
    per_episode.to_csv(output / "metrics_by_episode.csv", index=False)
    task_metrics.to_csv(output / "metrics_by_task.csv", index=False)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    random_stats.to_csv(output / "random_repeat_statistics.csv", index=False)
    for task_id, level in summary.groupby("task_id"):
        if (level.n_repeats_defined < 2).any():
            notices.append(f"{task_id}: some within-task repeat-bootstrap 95% CIs are undefined (null); at least two defined Context/generation repeats are required. Random-repeat SDs are reported separately.")
    if per_episode.mean_yield.isna().any():
        notices.append("Some episodes have zero measured recommendations. Conditional mean yield/success/best yield are undefined; budget metrics retain these episodes and all K slots.")
    if any(p > 0 for p in settings.context_percentages) and per_episode.context_count.max() == 0:
        notices.append("All tasks are too small for nonempty Context; nominal positive Context percentages realized as 0%.")
    if not settings.target_yields:
        notices.append("Target Yield Control unavailable: no target_yields requested; its figure is explicitly annotated.")
    return summary, notices


def make_plots(summary, output, settings):
    """Seven shared figures: one named task per column, never pooled statistics."""
    if "task_id" not in summary or summary.empty:
        raise ValueError("Task-column plotting requires nonempty summaries with task_id")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    notices = archive_previous_task_folders(output)
    columns = task_columns(summary)
    colors = {"Random": "#8299A5", "CDNP-Joint": "#709887", "Oracle": "#BC9A7B"}
    styles = {"Random": ("o", "--", 5.5), "CDNP-Joint": ("s", "-", 4.5), "Oracle": ("^", ":", 3.5)}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})
    joint = summary[summary.variant == "joint"]

    def grid(rows):
        return plt.subplots(rows, len(columns), figsize=(max(4.8, 4.7 * len(columns)), max(3.2, 2.8 * rows)),
                            squeeze=False, sharey="row")

    def title(ax, column, row, detail):
        name = textwrap.fill(columns[column][1], width=43, break_long_words=False, break_on_hyphens=False)
        ax.set_title(f"{name}\n{detail}" if row == 0 else detail, pad=8)

    def decorate(ax, label):
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#E9E9E9", linewidth=.6)
        ax.set_axisbelow(True)

    def get(data, task_id, metric, **filters):
        selected = data[(data.task_id == task_id) & (data.metric == metric)]
        for key, value in filters.items():
            selected = selected[selected[key] == value]
        return selected

    def save(fig, name, caption, legend=False):
        if legend:
            handles = {}
            for ax in fig.axes:
                lines, labels = ax.get_legend_handles_labels()
                for handle, label in zip(lines, labels):
                    handles.setdefault(label, handle)
            if handles:
                fig.legend(list(handles.values()), list(handles), loc="upper center", bbox_to_anchor=(.5, .998),
                           ncol=min(4, len(handles)), frameon=False, fontsize=8)
        caption += " Each column is one task; within-task means and repeat-bootstrap 95% CI."
        if summary.n_repeats_defined.max() < 2:
            caption += " CI unavailable (fewer than two repeats)."
        caption = textwrap.fill(caption, width=max(75, int(fig.get_figwidth() * 19)))
        fig.text(.5, .012, caption, ha="center", va="bottom", fontsize=7, color="#555555")
        fig.tight_layout(rect=(0, .11 if "\n" in caption else .07, 1, .93 if legend else .99))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{name}.{extension}", bbox_inches="tight")
        plt.close(fig)

    def bars(ax, task_id, metric, percentage):
        for i, method in enumerate(METHODS):
            selected = get(joint, task_id, metric, context_percentage=percentage, k=settings.plot_k, method=method)
            if selected.empty or not np.isfinite(selected.iloc[0]["mean"]):
                ax.text(i, 3, "N/A", ha="center", fontsize=8)
                continue
            row = selected.iloc[0]
            value = 100 * row["mean"]
            ax.bar(i, value, color=colors[method], width=.65)
            if value == 0:
                ax.text(i, 2, "0%", ha="center", fontsize=7, color="#555555")
            if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                ax.errorbar(i, value, yerr=[[max(0, value - 100 * row.ci_low)], [max(0, 100 * row.ci_high - value)]],
                            color="#454545", capsize=3, linewidth=.8)
            if metric == "mean_yield":
                ax.text(i, min(103, value + 3), f"repeats={int(row.n_repeats_defined)}/{int(row.n_repeats_total)}",
                        ha="center", fontsize=6)
        ax.set_xticks(range(3), METHODS, rotation=18)
        ax.set_ylim(0, 110)

    def line(ax, data, task_id, metric, x, label, color, **filters):
        selected = get(data, task_id, metric, **filters).sort_values(x)
        if selected.empty:
            return
        marker, linestyle, size = styles.get(label, ("o", "-", 3.5))
        ax.plot(selected[x], selected["mean"] * 100, marker=marker, linestyle=linestyle, label=label,
                color=color, markersize=size, linewidth=1.3, markerfacecolor="white")
        if len(selected) == 1:
            row = selected.iloc[0]
            value = row["mean"] * 100
            if np.isfinite(value) and np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                ax.errorbar(row[x], value, yerr=[[max(0, value - 100 * row.ci_low)],
                                                [max(0, 100 * row.ci_high - value)]],
                            color=color, capsize=3, linewidth=.8)
        else:
            ax.fill_between(selected[x].to_numpy(float), selected.ci_low.to_numpy(float) * 100,
                            selected.ci_high.to_numpy(float) * 100, color=color, alpha=.14, linewidth=0)

    levels = settings.context_percentages
    fig, axes = grid(2 * len(levels))
    for j, (task_id, _) in enumerate(columns):
        for p_index, percentage in enumerate(levels):
            for offset, (metric, label) in enumerate((("mean_yield", "Mean measured yield (%)"),
                                                     ("budget_mean_yield", "Yield utility per K slots (%)"))):
                row = 2 * p_index + offset
                bars(axes[row, j], task_id, metric, percentage)
                title(axes[row, j], j, row, f"Context {percentage:g}%, K={settings.plot_k}")
                decorate(axes[row, j], label)
    save(fig, "mean_yield_comparison", "Rows alternate conditional mean measured yield and sum of measured yields / K; unfilled slots have zero utility.")

    fig, axes = grid(len(levels))
    for j, (task_id, _) in enumerate(columns):
        for row, percentage in enumerate(levels):
            bars(axes[row, j], task_id, "success_rate", percentage)
            title(axes[row, j], j, row, f"Context {percentage:g}%, K={settings.plot_k}")
            decorate(axes[row, j], f"Measured yield ≥{settings.threshold:.0%} / K (%)")
    save(fig, "success_rate_comparison", "Success counts use the full requested budget K as denominator.")

    for metric, name, label in (("hit_at_k", "hit_at_k", f"Hit@K (yield ≥{settings.threshold:.0%}) (%)"),
                                ("best_yield_at_k", "best_yield_at_k", "Best measured yield@K (%)")):
        fig, axes = grid(len(levels))
        for j, (task_id, _) in enumerate(columns):
            for row, percentage in enumerate(levels):
                ax = axes[row, j]
                for method in METHODS:
                    line(ax, joint, task_id, metric, "k", method, colors[method], method=method, context_percentage=percentage)
                title(ax, j, row, f"Context {percentage:g}%")
                ax.set_xlabel("Experiment budget K")
                ax.set_xticks(settings.budgets)
                ax.set_ylim(-2, 102)
                decorate(ax, label)
        save(fig, name, "No measured recommendation: discovery utility = 0; no experimental yield is imputed.", legend=True)

    def context_axis(ax):
        ax.set_xlabel("Requested Context (%)")
        ax.set_xticks(levels)
        if len(levels) == 1:
            ax.set_xlim(levels[0] - .5, levels[0] + .5)
        ax.set_ylim(-2, 102)

    fig, axes = grid(3)
    for j, (task_id, _) in enumerate(columns):
        for row, (metric, label) in enumerate((("budget_mean_yield", "Yield utility per K slots (%)"),
                                              ("success_rate", "High-yield successes / K (%)"),
                                              ("budget_fulfillment", "Effective recommendations / K (%)"))):
            ax = axes[row, j]
            for method in METHODS:
                line(ax, joint, task_id, metric, "context_percentage", method, colors[method], method=method, k=settings.plot_k)
            title(ax, j, row, f"K={settings.plot_k}")
            context_axis(ax)
            decorate(ax, label)
    save(fig, "context_ablation", "Nested Context draws; each level uses its remaining unseen pool. One Context level produces one point per method.", legend=True)

    control = summary[summary.variant == "target_control"]
    fig, axes = grid(3)
    control_colors = ("#8299A5", "#709887", "#BC9A7B", "#A48C9C", "#8C8DB0")
    for j, (task_id, _) in enumerate(columns):
        for row, (metric, label) in enumerate((("mean_yield", "Mean measured yield (%)"),
                                              ("success_rate", "High-yield successes / K (%)"),
                                              ("budget_fulfillment", "Effective recommendations / K (%)"))):
            ax = axes[row, j]
            if control.empty:
                ax.text(.5, .5, "Unavailable: no target yields requested", ha="center", transform=ax.transAxes)
            for index, percentage in enumerate(levels):
                line(ax, control, task_id, metric, "target_y", f"Context {percentage:g}%",
                     control_colors[index % len(control_colors)], context_percentage=percentage, k=settings.plot_k)
            title(ax, j, row, f"K={settings.plot_k}")
            ax.set_xlabel("Requested target yield (fraction)")
            ax.set_xticks(settings.target_yields)
            ax.set_ylim(-2, 102)
            decorate(ax, label)
    save(fig, "target_yield_control", "Target-controlled samples keep generation order. Requested target_y is never treated as an observed yield.", legend=True)

    fig, axes = grid(4)
    for j, (task_id, _) in enumerate(columns):
        for row, (metric, label) in enumerate((("validity", "Training-support validity (%)"),
                                              ("uniqueness", "Proposal uniqueness (%)"),
                                              ("coverage", "Unseen grid coverage (%)"),
                                              ("match_ratio", "Valid grid match ratio (%)"))):
            ax = axes[row, j]
            for method in METHODS:
                line(ax, joint, task_id, metric, "context_percentage", method, colors[method], method=method, k=settings.plot_k)
            title(ax, j, row, f"Full proposal batch ({settings.num_samples} draws)")
            context_axis(ax)
            decorate(ax, label)
    save(fig, "generation_quality", "Coverage = distinct matched conditions in the full batch / unseen pool. Support validity is not chemical feasibility.", legend=True)
    return notices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", help="Saved config from the checkpoint's training run; required unless --replot")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", default="outputs/reaction_condition_recommendation")
    parser.add_argument("--replot", action="store_true", help="Rebuild shared task-column figures from cached results in output-dir without resampling")
    parser.add_argument("--task-names", help="Optional JSON mapping task IDs to readable chemical task names")
    parser.add_argument("--context-percentages", type=float, nargs="+", default=[0, 2.5, 5, 10])
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    parser.add_argument("--target-yields", type=float, nargs="*", default=[.2, .5, .8, .95])
    for name, default in (("num-samples", 256), ("sampling-steps", 20), ("seed", 2025),
                          ("context-repeats", 3), ("random-repeats", 100), ("bootstrap-repeats", 2000), ("plot-k", 10)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--threshold", type=float, default=.8)
    parser.add_argument("--match-tolerance", type=float, default=.25, help="RMS distance in training-standard-deviation units; categories must match exactly")
    parser.add_argument("--low-coverage", type=float, default=.1, help="Report generation coverage below this value")
    parser.add_argument("--max-tasks", type=int, help="Deterministic label-independent random subset of test reactions")
    parser.add_argument("--smoke-test", action="store_true", help="One test reaction, 32 samples, 4 steps, 1 Context draw, 5 Random draws, 200 bootstrap draws")
    parser.add_argument("--gpu")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    overrides = load_task_name_overrides(args.task_names)
    if args.replot:
        refresh_reports(local_path(args.output_dir), overrides)
        return
    if not args.config:
        parser.error("--config is required unless --replot is used")
    values = {k: getattr(args, k) for k in Settings.__dataclass_fields__}
    for name in ("context_percentages", "budgets", "target_yields"):
        values[name] = tuple(values[name])
    if args.smoke_test:
        values.update(num_samples=max(32, max(values["budgets"])), sampling_steps=4,
                      context_repeats=1, random_repeats=5, bootstrap_repeats=200)
        args.max_tasks = 1
    settings = Settings(**values)
    settings.validate()
    if args.max_tasks is not None and args.max_tasks < 1:
        raise ValueError("max_tasks must be positive")
    torch.set_num_threads(4)
    seed_everything(settings.seed)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    # Fail before loading data/features when the checkpoint is not usable joint diffusion.
    from src.util.utils import load_config
    supplied_config = load_config(args.config)
    checkpoint = Path(args.checkpoint or supplied_config.get("evaluation", {}).get("checkpoint", ""))
    if not checkpoint.is_file():
        raise FileNotFoundError("Supply --checkpoint or a saved config with evaluation.checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema") != NeuralDiffusionProcess.checkpoint_schema:
        raise ValueError("Legacy checkpoint cannot be evaluated with the current joint model; train a direct-joint-ndp-v1 checkpoint")
    if payload.get("hyper_parameters", {}).get("diffusion_cfg", {}).get("mode") != "joint":
        raise ValueError("Checkpoint is not diffusion.mode=joint; yield-only checkpoints cannot generate conditions")
    verified_training_config = validate_checkpoint_config(payload, configuration(args.config))
    del payload
    print(f"Loading joint checkpoint and HTE test split on {device}: {checkpoint.resolve()}", flush=True)
    config, data, model = load_run(args.config, str(checkpoint), device)
    validate_preprocessing(model)
    if config["data"]["dataset"] not in {"buchwald_hartwig_ahneman", "buchwald_hartwig_rinehart", "suzuki_miyaura_perera", "deoxyfluorination_nielsen"}:
        raise ValueError("Measured-grid evaluation requires one of the existing HTE datasets")
    print("Auditing row isolation, condition identities and fixed reaction systems...", flush=True)
    tasks, raw, split_info = audit_split(data, model.preprocessing)
    total_tasks = len(tasks)
    annotate_task_names(tasks, raw, config["data"].get("task_fields", []), overrides)
    if args.max_tasks is not None and args.max_tasks < total_tasks:
        indices = np.random.default_rng(stable_seed(settings.seed, "task_subset")).choice(total_tasks, args.max_tasks, replace=False)
        tasks = [tasks[i] for i in sorted(indices)]
    output = local_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": "reaction_condition_recommendation",
        "status": "running", "settings": asdict(settings), "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "config_path": str(Path(args.config).resolve()), "resolved_config": config,
        "split": "test", "split_audit": split_info, "task_ids": [t["task_id"] for t in tasks],
        "verified_checkpoint_training_config": verified_training_config,
        "n_available_test_tasks": total_tasks, "n_evaluated_tasks": len(tasks), "smoke_test": args.smoke_test,
        "device": device, "software": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "eta": 0.0, "matmul_precision": torch.get_float32_matmul_precision(),
        "sample_batch_size": settings.num_samples, "recommendation_backfill": False,
        "finetune": False, "finetune_note": "Standalone joint discovery uses the frozen checkpoint; evaluation.finetune is not applied.",
        "matching": {"categorical": "exact decoded raw identity; no category relaxation", "continuous": "nearest RMS standardized distance",
                     "tolerance": settings.match_tolerance, "standardization": "checkpoint training statistics", "tie_break": "condition_id",
                     "eligibility": "decodable allowed categories and finite continuous values; training-bound support validity is diagnostic, not a projection gate",
                     "deduplication": "retain highest sampled yield; target control retains first generated match; no redirect/backfill"},
        "preprocessing": model.preprocessing,
        "ranking": {"CDNP-Joint": "target_y=None; descending jointly sampled yield", "target_control": "generation order; clamped yield not scored",
                    "Random": "independent uniform permutations without replacement", "Oracle": "measured yield, evaluation-only upper bound"},
        "estimands": {"mean_yield": "mean measured yield among effective recommendations; null if none; conditional and potentially selective",
                      "budget_mean_yield": "sum of measured recommendation yields / requested K; unfilled slots have zero utility, not imputed experimental yields",
                      "success_rate": "number of measured yields >= threshold / K", "hit_at_k": "at least one measured yield >= threshold",
                      "best_yield_at_k": "best measured yield; zero discovery utility if no measured recommendation; see best_measured_yield for nullable actual yield",
                      "yield_improvement": "budget_mean_yield minus paired Random repeat mean (fraction; multiply by 100 for percentage points)",
                      "validity": "decodable allowed categories, finite continuous values within checkpoint training min/max; not a chemical-validity claim",
                      "uniqueness": "distinct valid raw proposals / valid proposals; continuous z rounded to 6 decimals",
                      "coverage": "distinct matched conditions in full batch / unseen candidate pool", "effective_count": "distinct measured recommendations in first K slots"},
        "context": "Uniform condition-identity sampling, nested across percentages; round(N*p/100), at least 1 for positive p, at most N-1. Actual counts saved. Remaining pool shared by all methods.",
        "replicates": "One identity per exact raw condition; Context observes first source-row replicate and excludes all same-condition replicates; scoring averages replicate measured yields after selection.",
        "report_scope": "per_task",
        "report_layout": "flat_task_columns",
        "task_names": {t["task_id"]: t["task_name"] for t in tasks},
        "task_output_directories": {t["task_id"]: "." for t in tasks},
        "aggregation": "For each task separately: average Random draws inside each Context/generation repeat, then equally average repeat means. No averaging across reaction tasks.",
        "confidence_interval": {"method": "within_task_repeat_percentile_bootstrap", "level": .95,
                                "unit": "Context/generation repeat", "paired_methods": True,
                                "minimum_defined_repeats": 2,
                                "interpretation": "Evaluation randomness for a fixed reaction; not generalization uncertainty across reaction systems."},
        "random_std": "RMS of Random-repeat sample SDs within the same task and Context episodes; separate from repeat_std of episode means and bootstrap CI",
        "surrogate_evaluation": False,
        "limitations": ["Data/split definition is compared with embedded checkpoint config when available; original source contents lack a training-time hash manifest.",
                        "Continuous projection scores the matched measured grid condition; it does not validate the off-grid generated condition.",
                        "Context ablation uses nested observations and therefore different remaining pools across percentages.",
                        "Within-task repeat-bootstrap confidence intervals describe evaluation randomness for that fixed reaction, not uncertainty across new reaction systems."],
    }
    if not verified_training_config:
        metadata["limitations"].append("Checkpoint has no embedded training config: split provenance could not be verified. Supplied run config must match training.")
    if split_info["train_test_reaction_overlap"]:
        metadata["limitations"].append("Train/test share reaction systems: this is within-system held-out-condition discovery, not unseen-reaction generalization.")
    if not config["data"].get("use_context", True):
        metadata["limitations"].append("Checkpoint training config disables Context; positive-Context evaluations probe a setting outside that training setup.")
    write_json(metadata, output / "evaluation_config.json")
    try:
        summary, notices = run_evaluation(model, tasks, raw, output, settings)
        notices.extend(make_plots(summary, output, settings))
        metadata.update(status="complete", warnings=notices)
        metadata = write_reports(summary, output, settings, metadata)
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(metadata, output / "evaluation_config.json")
        raise
    metadata.update(status="complete", warnings=notices)
    write_json(metadata, output / "evaluation_config.json")
    (output / "limitations.txt").write_text("\n".join(metadata["limitations"] + notices) + "\n")
    for notice in metadata["limitations"]:
        warnings.warn(notice, stacklevel=1)
    if notices:
        print(f"Evaluation notices: {len(notices)} (full list in limitations.txt)")
        for notice in notices[:8]:
            print(f"  {notice}")
    display = summary[(summary.variant == "joint") & (summary.k == settings.plot_k) & summary.metric.isin(
        ["mean_yield", "budget_mean_yield", "success_rate", "effective_count", "coverage"])]
    for task_id, group in display.groupby("task_id", sort=True):
        name = group.task_name.iloc[0]
        print(f"Task {name}: within-task repeat means at K={settings.plot_k} (yield/rate units: fractions; CI and SD in CSV):")
        print(group.pivot(index=["context_percentage", "method"], columns="metric", values="mean").to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"Saved all tables and seven PNG/PDF figures to {output}; one named task per figure column. See task_index.csv.")


if __name__ == "__main__":
    main()
