"""Molecular inputs for group holdout. Only molecule-local arrays are cached."""
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdPartialCharges

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
MODES = ("morgan", "graph", "hybrid")


@lru_cache(maxsize=16384)
def canonical(smiles):
    if not smiles or smiles == "__NONE__":
        return "__NONE__"
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError(f"Invalid component SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=4096)
def fingerprint(smiles):
    if smiles == "__NONE__":
        return np.zeros(2048)
    bits = _MORGAN.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles)).astype(float)
    return bits / max(1.0, np.linalg.norm(bits))


@lru_cache(maxsize=4096)
def neighborhoods(smiles):
    """Atom features and bond-weighted neighborhood means at distances 1–3."""
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError("The held role must have a molecular structure")
    table = Chem.GetPeriodicTable()
    rdPartialCharges.ComputeGasteigerCharges(mol)
    atoms = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        charge = atom.GetDoubleProp("_GasteigerCharge")
        atoms.append([z, atom.GetMass(), table.GetRcovalent(z), table.GetRvdw(z),
                      table.GetNOuterElecs(z), atom.GetFormalCharge(), atom.GetDegree(),
                      atom.GetTotalNumHs(), atom.GetIsAromatic(), atom.IsInRing(),
                      int(atom.GetHybridization()), charge if np.isfinite(charge) else 0.])
    adjacency = Chem.GetAdjacencyMatrix(mol, useBO=True).astype(float)
    adjacency /= np.maximum(1., adjacency.sum(axis=1, keepdims=True))
    hops = [np.asarray(atoms, dtype=float)]
    for _ in range(3):
        hops.append(adjacency @ hops[-1])
    return np.column_stack(hops)


def codes(frame, role, vocab):
    lookup = {name: i for i, name in enumerate(vocab)}
    return np.array([lookup[s] for s in frame[role]], dtype=int)


def molecular_inputs(frame, fields):
    result = frame.loc[:, fields].copy()
    for name in fields:
        result[name] = result[name].map(canonical)
    return result


def _atoms(vocab, enc):
    return [(neighborhoods(s) - enc["atom_center"]) / enc["atom_scale"] for s in vocab]


_ISOXAZOLE = Chem.MolFromSmarts("o1nccc1")
_ARYL_HALIDE = Chem.MolFromSmarts("c-[Cl,Br,I]")


def _isoxazole_features(mol, ring):
    """C3/C4/C5 substitution, attached carbonyls and historical exposure score."""
    sites = [mol.GetAtomWithIdx(i) for i in ring[2:]]
    substituted = [atom.GetDegree() - 2 for atom in sites]
    carbonyl = [int(any(
        neighbor.GetIdx() not in ring and neighbor.GetAtomicNum() == 6 and
        any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(neighbor).GetAtomicNum() == 8
            for b in neighbor.GetBonds()) for neighbor in atom.GetNeighbors())) for atom in sites]
    p, _, r = substituted
    # Historically only the C3 position discounts fused ring junctions.
    left = p - int(mol.GetRingInfo().NumAtomRings(ring[2]) > 1)
    pair = left * r
    exposure = 1 - left + sum(carbonyl) * (1 - pair) + 0.5 * (1 - left) * (1 - r)
    return [*(0.25 * np.array([left, *substituted[1:], *carbonyl])), 0.5 * pair, exposure]


@lru_cache(maxsize=4096)
def empirical_descriptor(smiles):
    """Reproduce the benchmark-developed 'rich' representation from SMILES alone."""
    local = np.zeros(9)
    scaffold = np.zeros(2048)
    scale = 1.
    if smiles != "__NONE__":
        mol = Chem.MolFromSmiles(smiles)
        rings = mol.GetSubstructMatches(_ISOXAZOLE)
        sites = mol.GetSubstructMatches(_ARYL_HALIDE)
        if len(rings) == 1:
            local[:8] = _isoxazole_features(mol, rings[0])
            scale = 0.25
        if len(sites) == 1:
            carbon, halogen = sites[0]
            distances = Chem.GetDistanceMatrix(mol)[carbon]
            distance = min((distances[a.GetIdx()] for a in mol.GetAtoms()
                            if a.GetIsAromatic() and a.GetAtomicNum() == 7
                            and distances[a.GetIdx()] < mol.GetNumAtoms()), default=np.inf)
            atom = mol.GetAtomWithIdx(halogen)
            local[8] = 80 / atom.GetMass() * (1 - 0.64 / np.sqrt(distance))
            atom.SetAtomicNum(0)
            scaffold = _MORGAN.GetFingerprintAsNumPy(mol).astype(float)
            scaffold /= max(1., np.linalg.norm(scaffold))
            scale = 0.15
    return np.concatenate((local, scaffold, scale * fingerprint(smiles)))


def design(vocab, enc):
    if enc["mode"] == "rich":
        return np.stack([empirical_descriptor(s) for s in vocab])
    blocks = []
    if enc["mode"] in ("morgan", "hybrid"):
        blocks.append(np.stack([fingerprint(s) for s in vocab]))
    if enc["mode"] in ("graph", "hybrid"):
        stats = np.stack([np.concatenate((a.mean(0), a.std(0), a.max(0)))
                          for a in _atoms(vocab, enc)])
        blocks.append(stats / enc["graph_scale"])
    if not blocks:
        raise ValueError("Unsupported role encoder. Retrain legacy role checkpoints.")
    return np.column_stack(blocks)


def fit_encoder(train, role, columns, mode):
    if mode not in (*MODES, "rich"):
        raise ValueError(f"Unknown role encoder {mode}")
    vocab = sorted(train[role].unique())
    enc = dict(role=role, vocab=vocab, mode=mode,
               others={k: sorted(train[k].unique()) for k in columns})
    if mode in ("graph", "hybrid"):
        x = np.vstack([neighborhoods(s) for s in vocab])
        std = x.std(0)
        enc.update(atom_center=x.mean(0), atom_scale=np.where(std > 1e-8, std, 1.))
        # Compare blocks on the same RMS distance scale, fitted on this fold only.
        graph = design(vocab, dict(enc, mode="graph", graph_scale=1.))
        scale = np.linalg.norm(graph - graph.mean(0)) / np.sqrt(len(vocab))
        enc["graph_scale"] = scale if scale > 1e-8 else 1.
    x = design(vocab, enc)
    center = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - center, full_matrices=False)
    enc.update(center=center, basis=vt[singular > 1e-8].T)
    return enc


def encode_task(frame, role, enc):
    vocab = sorted(frame[role].unique())
    ids = codes(frame, role, vocab)
    held = (design(vocab, enc) - enc["center"]) @ enc["basis"]
    parts = [held[ids]]
    for k, names in enc["others"].items():
        lookup = {s: i for i, s in enumerate(names)}
        block = np.zeros((len(frame), len(names) + 1), dtype=np.float32)
        block[np.arange(len(frame)), [lookup.get(s, len(names)) for s in frame[k]]] = 1
        parts.append(block[:, :-1])
    task = {"rxnfp": torch.tensor(np.column_stack(parts), dtype=torch.float32),
            "continuous": torch.empty(len(frame), 0), "categorical": {}}
    if enc["mode"] in ("graph", "hybrid"):
        atoms = _atoms(vocab, enc)
        sizes = np.array([len(a) for a in atoms])
        pooling = np.zeros((len(atoms), sizes.sum()), dtype=np.float32)
        pooling[np.repeat(np.arange(len(atoms)), sizes), np.arange(sizes.sum())] = 1
        pooling /= np.sqrt(sizes[:, None])
        task.update(atom_features=torch.tensor(np.vstack(atoms), dtype=torch.float32),
                    atom_pool=torch.from_numpy(pooling), molecule_ids=torch.from_numpy(ids))
    return task
