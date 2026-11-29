"""Role-aware Morgan count descriptors (arXiv:2609.22167, section IV-C4).

Reference: chinmaymirji/morgan-fp-yield-prediction/training_scripts/utils/common.py.
The regressor is R-DNP; fingerprint construction follows the reference layout.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .extract_features import parse_reaction


def generate_role_aware_morgan(reactions, settings):
    bits = int(settings["n_bits"])
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(settings["radius"]), fpSize=bits,
        includeChirality=bool(settings.get("use_chirality", True)),
    )

    @lru_cache(maxsize=100000)
    def fingerprint(smiles):
        counts = generator.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(smiles)).astype(np.float32)
        return np.log1p(np.minimum(counts, float(settings["count_clip"])))

    vectors = []
    for reaction in reactions:
        record = parse_reaction(reaction)
        roles = (record.reactants, record.agents, record.products)
        r, m, p = [sum((fingerprint(s) for s in role), np.zeros(bits, dtype=np.float32)) for role in roles]
        delta = p - (r + m)
        scalars = np.asarray([len(role) for role in roles] +
                             [float(bool(record.reactants)), float(bool(record.agents)),
                              sum(len(role) for role in roles)], dtype=np.float32)
        vectors.append(np.concatenate((r, m, p, p - r, delta, np.abs(delta), scalars)))
    return torch.from_numpy(np.asarray(vectors, dtype=np.float32))
