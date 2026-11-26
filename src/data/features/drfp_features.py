"""DRFP via the authors' encoder: https://github.com/reymond-group/drfp."""
from __future__ import annotations

import numpy as np
import torch


def generate_drfp(reactions, settings):
    try:
        from drfp import DrfpEncoder
    except ImportError as error:
        raise RuntimeError("Install drfp (pip install -r requirements.txt) before extracting DRFP") from error
    batch_size = int(settings.get("batch_size", 256))
    if batch_size < 1:
        raise ValueError("drfp.batch_size must be positive")
    vectors = []
    for start in range(0, len(reactions), batch_size):
        vectors.extend(DrfpEncoder.encode(
            reactions[start:start + batch_size],
            n_folded_length=int(settings["n_bits"]), radius=int(settings["radius"]),
            min_radius=int(settings.get("min_radius", 0)),
            rings=bool(settings.get("rings", True)),
            include_hydrogens=bool(settings.get("include_hydrogens", False)),
            root_central_atom=bool(settings.get("root_central_atom", True)),
        ))
    return torch.from_numpy(np.asarray(vectors, dtype=np.float32))
