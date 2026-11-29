"""RXNFP encoder, loaded only when current training features need computation."""
from __future__ import annotations

import random
import numpy as np
import torch


def format_rxnfp_inputs(reactions, settings):
    # Old saved feature snapshots omit this setting. Preserve their exact input
    # so existing checkpoints can still be evaluated with their trained features.
    mode = settings.get("input_format", "role_separated")
    if mode == "role_separated":
        return list(reactions)
    if mode != "precursors":
        raise ValueError("rxnfp.input_format must be 'precursors' or 'role_separated'")
    formatted = []
    for reaction in reactions:
        parts = reaction.split(">")
        if len(parts) != 3 or not parts[0] or not parts[2]:
            raise ValueError(f"Invalid RXNFP reaction: {reaction!r}")
        reactants, agents, products = parts
        # Match the pretrained reaction syntax: all precursors left of one >>.
        # Already core-only reactions retain their original SMILES and order.
        precursors = ".".join(sorted((reactants + "." + agents).split("."))) if agents else reactants
        formatted.append(f"{precursors}>>{products}")
    return formatted


def generate_rxnfp(reactions, settings) -> torch.Tensor:
    """Only called for structures absent from usable caches."""
    reactions = format_rxnfp_inputs(reactions, settings)
    force_cpu = bool(settings.get("force_cpu", False))
    batch_size = int(settings.get("batch_size", 32))
    if batch_size < 1:
        raise ValueError("rxnfp.batch_size must be positive")
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if not force_cpu and torch.cuda.is_available() else []
    try:
        # A cold cache must not change model initialization or sampling RNG.
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            try:
                from rxnfp.transformer_fingerprints import (
                    RXNBERTFingerprintGenerator, get_default_model_and_tokenizer,
                )
            except ImportError as error:
                raise RuntimeError("RXNFP is needed for uncached structures. Install requirements.txt and retry training.") from error
            model, tokenizer = get_default_model_and_tokenizer(
                model=settings.get("model_name", "bert_ft"), force_no_cuda=force_cpu,
            )
            model.eval()
            generator = RXNBERTFingerprintGenerator(model, tokenizer, force_no_cuda=force_cpu)
            vectors = []
            for start in range(0, len(reactions), batch_size):
                vectors.extend(generator.convert_batch(reactions[start:start + batch_size]))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return torch.as_tensor(vectors, dtype=torch.float32)


