"""Ridge estimates of yield changes across molecules and reaction conditions."""
from itertools import combinations

import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

from src.features.role_transfer import MODES, codes, design, encode_task, fit_encoder, molecular_inputs


def _other_features(frame, columns):
    # Partial pooling across combinations when a complete experimental grid is absent.
    singles = [frame[c].to_numpy(dtype=object) for c in columns]
    pairs = [a + "|" + b for a, b in combinations(singles, 2)]
    return np.column_stack(singles + pairs)


def _interactions(context, embedding):
    """Linear effects plus the tensor product of role and context features."""
    context = sparse.hstack([np.ones((context.shape[0], 1)), context], format="csr")
    i, j = context.nonzero()
    dim = embedding.shape[1]
    cross = sparse.csr_matrix(
        ((embedding[i]).ravel(),
         (np.repeat(i, dim), (j[:, None] * dim + np.arange(dim)).ravel())),
        shape=(context.shape[0], context.shape[1] * dim),
    )
    return sparse.hstack([context, cross], format="csr")


def _linear(model, features):
    coef, intercept = model
    return features @ coef + intercept


def _context_matrix(categories, raw):
    # Keep checkpoints independent of sklearn's serialized estimator layout.
    blocks = []
    for column, names in zip(raw.T, categories):
        lookup = {name: i for i, name in enumerate(names)}
        ids = np.array([lookup.get(s, -1) for s in column])
        present = np.flatnonzero(ids >= 0)
        blocks.append(sparse.csr_matrix((np.ones(len(present)), (present, ids[present])),
                                        shape=(len(ids), len(names))))
    return sparse.hstack(blocks, format="csr")


def fit_profiles(train, role, columns, config):
    """Regress the yield response of each condition on held-role descriptors."""
    if role in columns or not columns or "yield" in [role, *columns]:
        raise ValueError("Provide separate held and conditioning components")
    historical = "max_profile_weight" in config
    mode = config.get("encoder", "rich")
    if historical:
        if mode not in ("rich", "morgan") or "profile_weight" in config:
            raise ValueError("Historical blending requires rich or morgan and max_profile_weight only")
    elif mode == "rich":
        raise ValueError("Historical rich encoder requires max_profile_weight")
    weight = config["max_profile_weight" if historical else "profile_weight"]
    alpha = config["ridge"]
    if not 0 <= weight <= 1 or alpha <= 0:
        raise ValueError("Invalid blend or regularization")
    data = molecular_inputs(train, [role, *columns])
    data["yield"] = train["yield"].to_numpy(dtype=float)
    if not data["yield"].between(0, 1).all() or data[role].nunique() < 2:
        raise ValueError("Need at least two training components and yields in [0,1]")
    train = data
    encoder = fit_encoder(train, role, columns, mode)
    vocab = encoder["vocab"]
    cells, cell_ids = np.unique(train[columns].values.astype(str), axis=0, return_inverse=True)
    cell_ids = cell_ids.ravel()
    ids = codes(train, role, vocab)
    values = train["yield"].to_numpy()
    shape = (len(vocab), len(cells))
    sums, counts = np.zeros(shape), np.zeros(shape)
    np.add.at(sums, (ids, cell_ids), values)
    np.add.at(counts, (ids, cell_ids), 1)
    target = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    mean = target.sum(0) / (counts > 0).sum(0)
    residual = np.where(counts > 0, target - mean, 0)
    # Smooth additive and pair effects also cover never-observed cells.
    enc = OneHotEncoder(handle_unknown="ignore")
    context = enc.fit_transform(_other_features(train, columns))
    prior = Ridge(alpha=2.0 if historical else alpha, solver="lsqr").fit(context, values)
    state = dict(cells=cells.tolist(), mean=mean, counts=(counts > 0).sum(0),
                 encoder=encoder, categories=[c.tolist() for c in enc.categories_],
                 prior=(prior.coef_, prior.intercept_), residual=residual)
    state["max_weight" if historical else "profile_weight"] = weight
    x = design(vocab, encoder) - encoder["center"]
    gram = x @ x.T + alpha * np.eye(len(x))
    crossed = Ridge(alpha=1.0 if historical else alpha, solver="lsqr", tol=1e-5)
    scale = 0.5 if historical else 1.
    crossed.fit(_interactions(context, scale * (x @ encoder["basis"])[ids]), values)
    state.update(x=x, gram=gram, crossed=(crossed.coef_, crossed.intercept_))
    return state


def predict_profiles(state, test):
    enc = state["encoder"]
    role, columns = enc["role"], list(enc["others"])
    context = _context_matrix(state["categories"], _other_features(test, columns))
    prior = _linear(state["prior"], context)
    lookup = {tuple(c): i for i, c in enumerate(state["cells"])}
    ci = np.array([lookup.get(c, -1) for c in test[columns].itertuples(index=False, name=None)])
    vocab = sorted(test[role].unique())
    ids = codes(test, role, vocab)
    coverage = np.where(ci >= 0, state["counts"][ci], 0) / len(enc["vocab"])
    # Back off continuously for sparse cells. No test labels are needed.
    historical = "max_weight" in state
    if historical:
        mean = prior + np.minimum(1., 1.5 * coverage) * (state["mean"][ci] - prior)
    else:
        mean = np.where(ci >= 0, state["mean"][ci], prior)
    result = {"prior": prior.clip(0, 1), "cell": mean.clip(0, 1)}
    q = design(vocab, enc) - enc["center"]
    weights = np.linalg.solve(state["gram"], state["x"] @ q.T).T
    offset = weights @ state["residual"]
    pred = mean + offset[ids, ci] * (ci >= 0)
    scale = 0.5 if historical else 1.
    shared = _linear(state["crossed"], _interactions(context, scale * (q @ enc["basis"])[ids]))
    if historical:
        # Large signed interpolation coefficients indicate extrapolation.
        magnitude = np.abs(weights + 1 / len(enc["vocab"])).sum(axis=1)
        result["support"] = 1 / np.maximum(1, magnitude[ids]) ** 2
    result["local"] = pred.clip(0, 1)
    result["shared"] = shared.clip(0, 1)
    result["pooled"] = coverage * result["local"] + (1 - coverage) * result["shared"]
    return result


def role_task(state, frame, *, training=False, device="cpu", diagnostics=None):
    """Build an NDP task from SMILES. Only training tasks read the yield column."""
    enc = state["encoder"]
    role = enc["role"]
    inputs = molecular_inputs(frame, [role, *enc["others"]])
    task = encode_task(inputs, role, enc)
    if training:
        task["y"] = torch.tensor(frame["yield"].to_numpy()[:, None], dtype=torch.float32)
    else:
        estimates = predict_profiles(state, inputs)
        task["profile"] = torch.from_numpy(estimates["pooled"])
        if "max_weight" in state:
            task["profile_weight"] = torch.from_numpy(state["max_weight"] * estimates["support"])
        else:
            task["profile_weight"] = torch.full_like(task["profile"], state["profile_weight"])
        if diagnostics is not None:
            diagnostics.update(estimates)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in task.items()}


def train_model(task, config, profiles=None):
    from src.models.model import NeuralDiffusionProcess

    torch.manual_seed(config["seed"])
    model = NeuralDiffusionProcess.from_yield_task(task, config, profiles)
    return model.fit_yield_steps(task)


def predict(model, query, config):
    torch.manual_seed(config["seed"])
    settings = config["evaluation"]
    targets = torch.arange(len(query["rxnfp"]), device=model.device)
    samples = model.predict_yield(query, targets, settings["num_samples"],
                                  sampling_steps=settings["sampling_steps"],
                                  sample_batch_size=settings["sample_batch_size"])
    return samples.double().mean(0).cpu().numpy()


def select_model(train, role, columns, config):
    """Select by pooled out-of-fold predictions on training molecules only.

    Ridge parameters never enter the denoiser's loss, so each inner fold trains
    one network per representation. All preprocessing is refit per fold.
    """
    params = config["model"]
    if "max_profile_weight" in params:
        if "selection" in config:
            raise ValueError("Use either fixed historical parameters or a selection grid")
        fixed = dict(encoder=params.get("encoder", "rich"), ridge=params["ridge"],
                     max_profile_weight=params["max_profile_weight"])
        return dict(selected=fixed, groups=[], scores=[], reason="fixed historical parameters")
    search = config["selection"]
    modes, alphas, weights = (search[k] for k in ("encoders", "ridge", "profile_weight"))
    if (not modes or not set(modes) <= set(MODES) or not alphas or not weights
            or not all(a > 0 for a in alphas) or not all(0 <= w <= 1 for w in weights)
            or search["folds"] < 2):
        raise ValueError("Invalid group validation candidates")
    data = molecular_inputs(train, [role, *columns])
    data["yield"] = train["yield"].to_numpy(dtype=float)
    names = np.array(sorted(data[role].unique()))
    if "__NONE__" in names:
        raise ValueError("Missing held role cannot form a group")
    if len(names) < 3:
        # A two-molecule dataset cannot fit a profile after holding out a group.
        fixed = {k: config["model"][k] for k in ("encoder", "ridge", "profile_weight")}
        return dict(selected=fixed, groups=[], scores=[], reason="too few molecules for inner validation")
    cv = KFold(min(search["folds"], len(names)), shuffle=True, random_state=config["seed"])
    candidates = [(m, a, w) for m in modes for a in alphas for w in weights]
    estimates = np.full((len(candidates), len(train)), np.nan)
    groups = []
    for _, validation in cv.split(names):
        held = names[validation].tolist()
        mask = data[role].isin(held).to_numpy()
        fit = data.loc[~mask]
        query = data.loc[mask, [role, *columns]]
        if fit[role].nunique() < 2:
            raise ValueError("Too few inner training molecules. Increase selection.folds.")
        groups.append(held)
        for mode in modes:
            network = None
            for alpha in alphas:
                params = dict(config["model"], encoder=mode, ridge=alpha, profile_weight=0.)
                state = fit_profiles(fit, role, columns, params)
                q = role_task(state, query)
                if network is None:
                    task = role_task(state, fit, training=True)
                    net = train_model(task, dict(config, model=params), state)
                    network = predict(net, q, config)
                for weight in weights:
                    index = candidates.index((mode, alpha, weight))
                    estimates[index, mask] = (1 - weight) * network + weight * q["profile"].numpy()
    if not np.isfinite(estimates).all():
        raise ValueError("Incomplete or nonfinite out-of-fold predictions")
    scores = [dict(encoder=m, ridge=a, profile_weight=w,
                   validation_r2=float(r2_score(data["yield"], pred)))
              for (m, a, w), pred in zip(candidates, estimates)]
    winner = max(scores, key=lambda x: x["validation_r2"])
    return dict(selected={k: winner[k] for k in ("encoder", "ridge", "profile_weight")},
                groups=groups, scores=scores)
