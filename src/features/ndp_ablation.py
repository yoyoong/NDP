"""Precursor-only Morgan inputs and train-fitted transforms for the NDP factorial study."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
import torch


@lru_cache(maxsize=16384)
def canonical(smiles):
    if not smiles or smiles == "__NONE__":
        return "__NONE__"
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError(f"Invalid component {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def precursor_morgan(frame, conditions, settings):
    """Use the original six-block layout with an empty product side."""
    bits = settings["n_bits"]
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=settings["radius"], fpSize=bits, includeChirality=settings["use_chirality"])

    @lru_cache(maxsize=None)
    def fp(s):
        counts = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32)
        return np.log1p(np.minimum(counts, settings["count_clip"]))

    def block(columns):
        values = np.zeros((len(frame), bits), np.float32)
        lengths = np.zeros(len(frame), np.float32)
        for key in columns:
            for i, name in enumerate(frame[key]):
                if name != "__NONE__":
                    for s in name.split("."):
                        values[i] += fp(s)
                        lengths[i] += 1
        return values, lengths

    r, nr = block(["reactants"])
    m, nm = block(conditions)
    z = np.zeros_like(nr)
    scalars = np.column_stack([nr, nm, z, nr > 0, nm > 0, nr + nm])
    return np.column_stack([r, m, np.zeros_like(r), -r, -(r + m), r + m, scalars])


def encode(train, query, conditions, settings, svd, seed):
    """Fit on train only, including the zero-column mask, mean, SVD and vocabularies."""
    a = precursor_morgan(train, conditions, settings)
    b = precursor_morgan(query, conditions, settings)
    if svd:
        active = np.ptp(a, axis=0) > 0
        # Centered truncated SVD. Retain up to 256 components, dropping null directions.
        n = min(256, len(a) - 1, int(active.sum()))
        if n == 0:
            raise ValueError("Constant training fingerprints")
        reducer = PCA(n_components=n, svd_solver="randomized", random_state=seed)
        reducer.fit(a[:, active].astype(np.float64))
        keep = reducer.singular_values_ > reducer.singular_values_[0] * 1e-8
        a, b = [reducer.transform(x[:, active])[:, keep].astype(np.float32) for x in (a, b)]
    vocabs = {k: {s: i for i, s in enumerate(sorted(set(train[k]) | {"__NONE__"}))}
              for k in conditions}

    def task(data, x):
        cats = {k: torch.tensor([v.get(s, v["__NONE__"]) for s in data[k]])
                for k, v in vocabs.items()}
        return dict(rxnfp=torch.from_numpy(np.ascontiguousarray(x)), categorical=cats,
                    continuous=torch.empty(len(data), 0))

    fit = task(train, a)
    fit["y"] = torch.tensor(train["yield"].to_numpy()[:, None], dtype=torch.float32)
    return fit, task(query, b), {k: len(v) for k, v in vocabs.items()}


def ridge_predictions(train, query, sizes, alphas):
    """Regularized linear regression on the same core plus explicit condition indicators."""
    def matrix(task):
        x = task["rxnfp"].numpy()
        blocks = [sparse.csr_matrix(x, dtype=np.float64)]
        for k, size in sizes.items():
            blocks.append(sparse.eye(size, format="csr")[task["categorical"][k].numpy()])
        return sparse.hstack(blocks, format="csr")

    a, b = matrix(train), matrix(query)
    y = train["y"].numpy().ravel()
    return {alpha: Ridge(alpha=alpha, solver="lsqr", tol=1e-5).fit(a, y).predict(b).clip(0, 1)
            for alpha in alphas}
