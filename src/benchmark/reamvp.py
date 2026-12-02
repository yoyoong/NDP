"""ReaMVP preparation, full rnn_geo stage-two fine-tuning and BH yield prediction.

The sequence and geometry RNNs are the unchanged upstream implementations.
SchNet uses equivalent native PyTorch GraphConv/mean pooling operations. Frozen
coordinates, features and radius edges come from the author's BH graph archive.
No DGL, ASE or coordinate regeneration is required by preparation or prediction.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pickle
import random
import shutil
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_json, sha256, write_json,
)
from src.util.artifacts import ROOT, local_path

REVISION = "35db27af76f313f8a3aabf05d84cb528689262e3"
YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
PRETRAINED_FILE = "checkpoint/rnn_geo/stage2_256_0.001_cos_mse_1.0_1.0_1_best.pt"
ARCHITECTURE = {"vocab_size": 142, "smiles_embed_size": 256, "smiles_hidden_dim": 128,
                "smiles_layers": 2, "smiles_dropout": .3, "geo_hidden_dim": 128,
                "geo_filters": 128, "geo_interactions": 4, "geo_gaussians": 64,
                "geo_cutoff": 10., "geo_rnn_hidden_dim": 128, "geo_rnn_layers": 2,
                "geo_rnn_dropout": .3, "predictor_layers": 2, "predictor_dropout": .1}
STATE_KEYS = ("smiles_rnn_state_dict", "geo_state_dict", "geo_rnn_state_dict", "predictor_state_dict")


def reaction_components(reaction):
    """BH order: aryl, amine, precatalyst, ligand, base, additive, product."""
    parts = reaction.split(">>")
    if len(parts) != 2:
        raise ValueError("ReaMVP BH expects six reactant/condition components followed by >>product")
    components = parts[0].split(".") + [parts[1]]
    if len(components) != 7 or any(not value or ">" in value or "." in value for value in components):
        raise ValueError("ReaMVP's BH adapter requires six reactant/condition molecules and one product")
    return tuple(components)


def encode_reactions(reactions, vocab):
    from models.reamvp.source.tokenization import split_line

    result, truncated, unknown = [], 0, 0
    for reaction in reactions:
        parts = reaction_components(reaction)
        groups = [".".join(parts[:2]), ".".join(parts[2:6]), parts[6]]
        indices = [vocab["BOS"]]
        for i, text in enumerate(groups):
            if i:
                indices.append(vocab["SEP"])
            indices.extend(vocab.get(token, vocab["UNK"]) for token in split_line(text))
        truncated += int(len(indices) > 511)
        indices = indices[:511] + [vocab["EOS"]]
        unknown += indices.count(vocab["UNK"])
        result.append(indices)
    return result, {"n_truncated_inputs": truncated, "n_unknown_tokens": unknown}


class _DGLRecord:
    """Inert holders for the fixed DGL 1.0 graph pickle's Python states only."""
    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state

    @staticmethod
    def _reconstruct_scheme(*args):
        return _DGLRecord(*args)


class _GraphArchiveReader(pickle.Unpickler):
    def find_class(self, module, name):
        # None of these objects is executed as a DGL graph. Only tensors in
        # their serialized node frames and COO arrays are extracted below.
        allowed = {("dgl.heterograph", "DGLGraph"), ("dgl._ffi.object", "_new_object"),
                   ("dgl.heterograph_index", "HeteroGraphIndex"),
                   ("dgl.heterograph_index", "HeteroPickleStates"),
                   ("dgl.frame", "Frame"), ("dgl.frame", "Column"), ("dgl.frame", "Scheme")}
        if module.startswith("dgl"):
            if (module, name) not in allowed:
                raise ValueError(f"Unsupported DGL archive object: {module}.{name}")
            return _DGLRecord
        return super().find_class(module, name)


def read_graph_archive(path):
    """Read the hash-pinned upstream pickle without importing DGL's C extension."""
    with Path(path).open("rb") as handle:
        return _GraphArchiveReader(handle).load()


def archive_molecules(raw):
    import numpy as np

    molecules = {}
    for smiles, (_, graph) in raw[2].items():
        state = graph.state
        version, _, arrays = state["_graph"].state.state
        if version != 2 or len(arrays) != 2 or len(state["_node_frames"]) != 1:
            raise ValueError("Upstream graph archive must contain homogeneous COO graphs in version 2 format")
        frame = state["_node_frames"][0].state
        columns = frame["_columns"]
        if any(columns[key].state["index"] is not None for key in ("feature", "position")):
            raise ValueError("Sliced DGL node columns are not supported")
        features = columns["feature"].state["storage"].cpu().numpy().copy()
        positions = columns["position"].state["storage"].cpu().numpy().copy()
        src, dst = (array.cpu().numpy().copy() for array in arrays)
        if (features.shape != (frame["_num_rows"], 133) or positions.shape != (len(features), 3)
                or src.ndim != 1 or src.shape != dst.shape
                or len(src) != state["_edge_frames"][0].state["_num_rows"]
                or min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= len(features)
                or not np.isfinite(features).all() or not np.isfinite(positions).all()):
            raise ValueError(f"Invalid upstream molecule graph: {smiles}")
        molecules[smiles] = {"features": features, "positions": positions, "src": src, "dst": dst}
    return molecules


def save_graph_cache(molecules, path):
    import numpy as np

    names = sorted(molecules)
    values = [molecules[name] for name in names]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, smiles=np.asarray(names),
        node_ptr=np.r_[0, np.cumsum([len(g["features"]) for g in values])],
        edge_ptr=np.r_[0, np.cumsum([len(g["src"]) for g in values])],
        **{key: np.concatenate([g[key] for g in values]) for key in ("features", "positions", "src", "dst")})


def load_graph_cache(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("smiles", "node_ptr", "edge_ptr", "features", "positions", "src", "dst")}
        result = {}
        for i, name in enumerate(arrays["smiles"]):
            ns, ne = arrays["node_ptr"][i:i + 2]
            es, ee = arrays["edge_ptr"][i:i + 2]
            result[str(name)] = {key: arrays[key][ns:ne] for key in ("features", "positions")}
            result[str(name)].update({key: arrays[key][es:ee] for key in ("src", "dst")})
    return result


def graph_bank(catalog, reactions, device):
    """Encode each unique molecule once, retaining all reaction multiplicities."""
    import numpy as np
    import torch

    components = [reaction_components(text) for text in reactions]
    names = sorted({name for row in components for name in row})
    missing = set(names) - set(catalog)
    if missing:
        raise ValueError(f"ReaMVP's frozen BH geometry does not contain molecules: {sorted(missing)}")
    lookup = {name: i for i, name in enumerate(names)}
    values = [catalog[name] for name in names]
    offsets = np.r_[0, np.cumsum([len(g["features"]) for g in values])]
    features = torch.tensor(np.concatenate([g["features"] for g in values]), dtype=torch.float32, device=device)
    positions = torch.tensor(np.concatenate([g["positions"] for g in values]), dtype=torch.float32, device=device)
    src, dst = (torch.tensor(np.concatenate([g[key] + offset for g, offset in zip(values, offsets)]),
                             dtype=torch.long, device=device) for key in ("src", "dst"))
    n = len(features)
    bank = {"features": features, "positions": positions, "src": src, "dst": dst,
            "out_norm": torch.bincount(src, minlength=n).clamp(min=1).to(features.dtype).pow(-.5),
            "in_norm": torch.bincount(dst, minlength=n).clamp(min=1).to(features.dtype).pow(-.5),
            "node_molecule": torch.repeat_interleave(torch.arange(len(names), device=device),
                                                       torch.tensor(np.diff(offsets), device=device)),
            "molecule_sizes": torch.tensor(np.diff(offsets), dtype=torch.float32, device=device)}
    indices = torch.tensor([[lookup[name] for name in row] for row in components], device=device)
    return bank, indices


def build_network(**settings):
    """Match the upstream parameter layout and DGL GraphConv(norm='both') math."""
    import torch
    from torch import nn
    from models.reamvp.source.rnn import EmbedLSTMSMILES, GeoLSTM, MLP

    c = {**ARCHITECTURE, **settings}

    class ShiftedSoftplus(nn.Module):
        def forward(self, x):
            return torch.nn.functional.softplus(x) - torch.log(torch.tensor(2.)).item()

    class GaussianSmearing(nn.Module):
        def __init__(self):
            super().__init__()
            offset = torch.linspace(0, c["geo_cutoff"], c["geo_gaussians"])
            self.coeff = -.5 / (offset[1] - offset[0]).item() ** 2
            self.register_buffer("offset", offset)

        def forward(self, distance):
            return torch.exp(self.coeff * (distance[:, None] - self.offset[None, :]).square())

    class GraphConvolution(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(c["geo_filters"], c["geo_filters"]))
            self.bias = nn.Parameter(torch.zeros(c["geo_filters"]))
            nn.init.xavier_uniform_(self.weight)

        def forward(self, bank, x, weights):
            x = x * bank["out_norm"][:, None]
            messages = x[bank["src"]] * weights
            aggregated = x.new_zeros(x.shape).index_add_(0, bank["dst"], messages)
            return (aggregated @ self.weight) * bank["in_norm"][:, None] + self.bias

    class CFConv(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.gnn = GraphConvolution()
            self.lin1 = nn.Linear(c["geo_hidden_dim"], c["geo_filters"], bias=False)
            self.lin2 = nn.Linear(c["geo_filters"], c["geo_hidden_dim"])
            self.nn = mlp

        def forward(self, bank, x, attributes):
            return self.lin2(self.gnn(bank, self.lin1(x), self.nn(attributes)))

    class InteractionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(c["geo_gaussians"], c["geo_filters"]),
                                     ShiftedSoftplus(), nn.Linear(c["geo_filters"], c["geo_filters"]))
            self.conv = CFConv(self.mlp)
            self.act = ShiftedSoftplus()
            self.lin = nn.Linear(c["geo_hidden_dim"], c["geo_hidden_dim"])

        def forward(self, bank, x, attributes):
            return self.lin(self.act(self.conv(bank, x, attributes)))

    class SchNet(nn.Module):
        def __init__(self):
            super().__init__()
            # This unused ASE buffer is retained for exact checkpoint loading.
            self.register_buffer("atomic_mass", torch.zeros(119, dtype=torch.float64))
            self.embedding = nn.Linear(133, c["geo_hidden_dim"])
            self.distance_expansion = GaussianSmearing()
            self.interactions = nn.ModuleList([InteractionBlock() for _ in range(c["geo_interactions"])])
            self.lin1 = nn.Linear(c["geo_hidden_dim"], c["geo_hidden_dim"])
            self.act = ShiftedSoftplus()
            self.lin2 = nn.Linear(c["geo_hidden_dim"], c["geo_hidden_dim"])

        def forward(self, bank):
            h = self.embedding(bank["features"])
            distance = (bank["positions"][bank["src"]] - bank["positions"][bank["dst"]]).norm(dim=-1)
            attributes = self.distance_expansion(distance)
            for interaction in self.interactions:
                h = h + interaction(bank, h, attributes)
            h = self.lin2(self.act(self.lin1(h)))
            pooled = h.new_zeros((len(bank["molecule_sizes"]), h.shape[1]))
            return pooled.index_add_(0, bank["node_molecule"], h) / bank["molecule_sizes"][:, None]

    class ReaMVP(nn.Module):
        def __init__(self):
            super().__init__()
            self.SMILESRNNModel = EmbedLSTMSMILES(c["vocab_size"], c["smiles_embed_size"],
                c["smiles_hidden_dim"], True, c["smiles_layers"], c["smiles_dropout"], True)
            self.GeoModel = SchNet()
            self.GeoRNNModel = GeoLSTM(c["geo_hidden_dim"], c["geo_rnn_hidden_dim"], True,
                                       c["geo_rnn_layers"], c["geo_rnn_dropout"], True)
            dimension = 2 * (c["smiles_hidden_dim"] + c["geo_rnn_hidden_dim"])
            self.Predictor = MLP(dimension, dimension, 1, c["predictor_layers"], c["predictor_dropout"], False)

        def forward(self, ids, lengths, bank, molecule_indices, geometry=None):
            sequence = self.SMILESRNNModel(ids, lengths)
            geometry = self.GeoModel(bank) if geometry is None else geometry
            counts = torch.full((len(ids),), molecule_indices.shape[1], dtype=torch.long)
            geometry = self.GeoRNNModel(geometry[molecule_indices.reshape(-1)], counts)
            return self.Predictor(torch.cat([sequence, geometry], dim=1)).reshape(-1)

    return ReaMVP()


def load_components(model, state):
    for name, key in zip(("SMILESRNNModel", "GeoModel", "GeoRNNModel", "Predictor"), STATE_KEYS):
        getattr(model, name).load_state_dict(state[key], strict=True)


def _assets(checkpoint, *, role):
    root = Path(checkpoint)
    settings = read_json(root / "config.json")
    if (settings.get("model") != "reamvp" or settings.get("version") != 1
            or settings.get("variant") != "rnn_geo" or settings.get("role") != role):
        raise ValueError(f"ReaMVP requires {role} rnn_geo assets, not a different variant or BH-finetuned initialization")
    for kind in ("vocab", "graph_cache"):
        path = root / settings[kind]
        if sha256(path) != settings[kind + "_sha256"]:
            raise ValueError(f"ReaMVP {kind} checksum mismatch: {path}")
    return settings, read_json(root / settings["vocab"]), load_graph_cache(root / settings["graph_cache"])


def _collate(rows):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    tokens, indices, labels = zip(*rows)
    # The original collator pads with 0 (UNK), although the vocabulary's PAD=4.
    return (pad_sequence([torch.tensor(t) for t in tokens], batch_first=True, padding_value=0),
            torch.tensor([len(t) for t in tokens]), torch.stack(indices),
            torch.tensor(labels, dtype=torch.float32))


def create_predictor(checkpoint, train_data, *, device, batch_size=128):
    return ReaMVPPredictor(checkpoint, device=device, batch_size=batch_size)


class ReaMVPPredictor:
    def __init__(self, checkpoint, *, device, batch_size=128):
        import torch

        root = Path(checkpoint)
        self.settings, self.vocab, self.catalog = _assets(root, role="yield_finetuned")
        saved = read_json(root / "benchmark.json")
        if saved.get("model") != "reamvp" or saved.get("label_transform") != {"type": "fraction", "scale": 100.0}:
            raise ValueError("Not a calibrated ReaMVP yield checkpoint")
        self.model = build_network(**self.settings["architecture"])
        load_components(self.model, torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.device, self.batch_size = device, batch_size
        self.checkpoint_sha256 = sha256(root / "pytorch_model.bin")
        self.metadata = {"implementation": "official_RNNs_and_native_PyTorch_SchNet", "revision": REVISION,
                         "variant": "rnn_geo", "label_transform": saved["label_transform"],
                         "training": saved["training"], "split_identity": saved.get("split_identity"),
                         "n_truncated_inputs": 0, "n_unknown_tokens": 0,
                         "geometry": "official_frozen_BH_conformers_features_and_radius_edges",
                         "graph_cache_sha256": self.settings["graph_cache_sha256"]}

    def predict(self, reactions):
        import numpy as np
        import torch

        if not reactions:
            return np.empty(0)
        tokens, statistics = encode_reactions(reactions, self.vocab)
        for key, value in statistics.items():
            self.metadata[key] += value
        bank, indices = graph_bank(self.catalog, reactions, self.device)
        result = []
        with torch.inference_mode():
            geometry = self.model.GeoModel(bank)
            for start in range(0, len(tokens), self.batch_size):
                rows = [(t, i, 0.) for t, i in zip(tokens[start:start + self.batch_size],
                                                  indices[start:start + self.batch_size])]
                ids, lengths, molecule_indices, _ = _collate(rows)
                values = self.model(ids.to(self.device), lengths, bank, molecule_indices, geometry)
                result.append(values.cpu().numpy().astype(np.float64))
        return np.concatenate(result) * 100.


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=50, train_batch_size=128, learning_rate=None, seed=42,
                    split_identity=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    root, output = Path(checkpoint), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output exists: {output}; use a new --checkpoint-dir or --mode evaluate")
    if train_data is None or len(train_data.labels) < 2:
        raise ValueError("ReaMVP needs at least two training rows")
    learning_rate = 1e-3 if learning_rate is None else learning_rate
    if min(epochs, train_batch_size, batch_size) < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch sizes and learning-rate must be positive")
    settings, vocab, catalog = _assets(root, role="pretrained_stage2")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_network(**settings["architecture"])
    load_components(model, torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True))
    model.to(device)
    tokens, statistics = encode_reactions(train_data.reactions, vocab)
    bank, indices = graph_bank(catalog, train_data.reactions, device)
    rows = [(t, i, float(label) / 100.) for t, i, label in zip(tokens, indices, train_data.labels)]
    loader = DataLoader(rows, batch_size=train_batch_size, shuffle=True, drop_last=False,
                        collate_fn=_collate, generator=torch.Generator().manual_seed(seed))
    groups = [{"params": module.parameters(), "lr": learning_rate} for module in
              (model.Predictor, model.SMILESRNNModel, model.GeoModel, model.GeoRNNModel)]
    optimizer = torch.optim.Adam(groups, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=.3)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for ids, lengths, molecule_indices, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            values = model(ids.to(device), lengths, bank, molecule_indices)
            loss = torch.nn.functional.mse_loss(values, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite ReaMVP training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
        scheduler.step()
        history.append(total / len(rows))
        print(f"[train] {output.name} epoch={epoch + 1}/{epochs} loss={history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    state = {key: getattr(model, name).state_dict() for name, key in
             zip(("SMILESRNNModel", "GeoModel", "GeoRNNModel", "Predictor"), STATE_KEYS)}
    torch.save(state, output / "pytorch_model.bin")
    shutil.copyfile(root / settings["vocab"], output / "vocab.json")
    shutil.copyfile(root / settings["graph_cache"], output / "molecule_graphs.npz")
    write_json(output / "config.json", {**settings, "role": "yield_finetuned", "vocab": "vocab.json",
                                       "graph_cache": "molecule_graphs.npz"})
    training = {"initial_checkpoint": str(root.resolve()), "initial_checkpoint_sha256": sha256(root / "pytorch_model.bin"),
                "initialization": "official_self_supervised_then_supervised_stage2_rnn_geo",
                "pretrained_modules_loaded": list(STATE_KEYS), "epochs": epochs, "seed": seed,
                "train_batch_size": train_batch_size, "learning_rate": learning_rate,
                "optimizer": "torch.optim.Adam", "weight_decay": 0., "adam_epsilon": 1e-8,
                "scheduler": "MultiStepLR", "milestones": [100], "gamma": .3,
                "loss": "MSE_on_fraction_yields", "normalize": 0, "drop_last": False,
                "selection": "final_fixed_epoch", "n_train": len(rows), "epoch_train_loss": history,
                "input_statistics": statistics, "recipe": "fixed_upstream_finetuning_example; no_test_tuning"}
    write_json(output / "benchmark.json", {"version": 1, "model": "reamvp", "yield_units": "percent",
        "split_identity": split_identity, "label_transform": {"type": "fraction", "scale": 100.0},
        "training": training})
    del model, optimizer, scheduler, loader, rows, state, bank, indices, values, loss
    return create_predictor(output, None, device=device, batch_size=batch_size)


def prepare_assets(root, *, workers=4, repeats=5, seed=42):
    import numpy as np
    import pandas as pd
    import torch

    root = local_path(root)
    source_dir, data_dir, pretrained = root / "source", root / "data/Buchwald-Hartwig", root / "pretrained/rnn_geo"
    source_dir.mkdir(parents=True, exist_ok=True)
    previous_path = root / "provenance.json"
    previous = read_json(previous_path).get("files", {}) if previous_path.is_file() else {}
    upstream = f"https://raw.githubusercontent.com/Meteor-han/ReaMVP/{REVISION}/"
    yields = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    files_to_names = {"README.md": "upstream_README.md", "LICENSE": "ReaMVP_LICENSE",
                     "models/rnn.py": "rnn.py", "models/schnet.py": "schnet.py", "models/reaction.py": "reaction.py",
                     "downstream/training.py": "downstream_training.py", "downstream/prepare_data.py": "downstream_prepare_data.py",
                     "downstream/utils_ds.py": "utils_ds.py", "utils.py": "upstream_utils.py",
                     "data_utils/merge_data.py": "merge_data.py", "pretraining_stage1.py": "pretraining_stage1.py",
                     "pretraining_stage2.py": "pretraining_stage2.py"}
    workbook = data_dir / "Dreher_and_Doyle_input_data.xlsx"
    graph_archive, vocab_archive = data_dir / "official_BH_graphs.pt", source_dir / "merge_vocab_frequency.pt"
    original_weights = root / "pretrained/upstream_stage2_rnn_geo.pt"
    jobs = [(upstream + path, source_dir / name) for path, name in files_to_names.items()]
    jobs += [(upstream + PRETRAINED_FILE, original_weights),
             (upstream + "data/BH/BH_index_dgl_dict.pt", graph_archive),
             (upstream + "data/pretraining_data/merge_vocab_frequency.pt", vocab_archive),
             (yields + "data/Buchwald-Hartwig/" + workbook.name, workbook),
             (yields + "rxn_yields/data.py", source_dir / "rxn_yields_data.py"),
             (yields + "LICENSE", source_dir / "rxn_yields_LICENSE")]
    def fetch(job):
        url, target = job
        relative = target.relative_to(root).as_posix()
        record = download_file(url, target, previous.get(relative))
        print(f"[asset] {relative}", flush=True)
        return relative, record
    with ThreadPoolExecutor(max_workers=workers) as executor:
        files = dict(executor.map(fetch, jobs))
    tree = ast.parse((source_dir / "merge_data.py").read_text())
    selected = [node for node in tree.body if
                isinstance(node, ast.FunctionDef) and node.name == "split_line" or
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                    and t.id in {"Elements_2", "Elements_2_lower"} for t in node.targets)]
    (source_dir / "tokenization.py").write_text(
        '# Derived without semantic changes from pinned MIT-licensed data_utils/merge_data.py.\n'
        '# See ReaMVP_LICENSE and provenance.json.\n' + ast.unparse(ast.Module(body=selected, type_ignores=[])) + '\n')
    with vocab_archive.open("rb") as handle:
        vocab = pickle.load(handle)
    raw = read_graph_archive(graph_archive)
    molecules = archive_molecules(raw)
    graph_cache = data_dir / "molecule_graphs.npz"
    save_graph_cache(molecules, graph_cache)
    frozen = source_dir / "bh_smiles_reference.json"
    reference = read_json(ROOT / "models/yieldbert/source/bh_smiles_reference.json")
    if (sha256(workbook) != reference["source_workbook_sha256"]
            or sha256(source_dir / "rxn_yields_data.py") != reference["builder_sha256"]):
        raise ValueError("BH workbook/builder differ from the common frozen reference")
    shutil.copyfile(ROOT / "models/yieldbert/source/bh_smiles_reference.json", frozen)
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    reactions = build_official_reactions(frame, reference)
    by_components = {reaction_components(text): (i, label) for i, (text, label) in enumerate(zip(reactions, frame["Output"]))}
    tokens, statistics = encode_reactions(reactions, vocab)
    seen = set()
    for components, official_tokens, _, label in raw[0]:
        index, expected = by_components[tuple(components[:-1])]
        if (index in seen or not np.isclose(label * 100., expected, rtol=0, atol=1e-8)
                or tokens[index] != official_tokens):
            raise ValueError("ReaMVP BH sample identity, label or exact token IDs differ from the shared source")
        seen.add(index)
    if len(seen) != len(frame) or len(frame) != 3955:
        raise ValueError("Incomplete ReaMVP BH data alignment")
    pretrained.mkdir(parents=True, exist_ok=True)
    original = torch.load(original_weights, map_location="cpu", weights_only=False)
    # Drop optimizer and pretraining metrics only; keep every learned tensor.
    converted = {key: original[key] for key in STATE_KEYS}
    torch.save(converted, pretrained / "pytorch_model.bin")
    write_json(pretrained / "vocab.json", vocab)
    write_json(pretrained / "config.json", {"version": 1, "model": "reamvp", "variant": "rnn_geo",
        "role": "pretrained_stage2", "revision": REVISION, "architecture": ARCHITECTURE,
        "vocab": "vocab.json", "vocab_sha256": sha256(pretrained / "vocab.json"),
        "graph_cache": "../../data/Buchwald-Hartwig/molecule_graphs.npz", "graph_cache_sha256": sha256(graph_cache)})
    # Check all checkpoint tensors, including the supervised pretrained head.
    load_components(build_network(**ARCHITECTURE), converted)
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01",
              "sha256": sha256(workbook), "yield_units": "percent", "reaction_reference": "../../source/bh_smiles_reference.json",
              "reaction_reference_sha256": sha256(frozen)}
    paths = generate_random_splits(data_dir, source, len(frame), repeats=repeats, seed=seed, dataset="buchwald_hartwig_ahneman")
    generated = [frozen, graph_cache, pretrained / "pytorch_model.bin", pretrained / "vocab.json",
                 pretrained / "config.json", source_dir / "tokenization.py"]
    write_json(previous_path, {"version": 1, "repositories": {
        "reamvp": {"url": "https://github.com/Meteor-han/ReaMVP", "revision": REVISION},
        "rxn_yields": {"url": "https://github.com/rxn4chemistry/rxn_yields", "revision": YIELDS_REVISION}},
        "files": files, "generated": {p.relative_to(root).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in generated},
        "alignment": {"n_rows": len(frame), "n_molecules": len(molecules), "all_token_ids_match": True,
                      "all_labels_and_reactions_match": True, "input_statistics": statistics,
                      "max_sequence_length": max(map(len, tokens))},
        "adaptations": ["Native PyTorch SchNet preserves upstream GraphConv degree normalization and parameter layout",
                        "Original BH molecular conformers/features/edges retained; no RDKit coordinate regeneration",
                        "Full rnn_geo branch and pretrained predictor retained; checkpoint tensors establish LSTM architecture",
                        "Unique molecule graph encoding retains reaction order and multiplicity",
                        "Same six grouped index JSONs as other models; final fixed epoch without test selection"]})
    print(f"Prepared ReaMVP: {len(paths)} ratio JSONs / {len(paths) * repeats} runs; "
          f"{len(molecules)} frozen molecule graphs; exact official token IDs", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--model-root", default=str(ROOT / "models/reamvp"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("workers/repeats must be positive and split seeds must fit in uint32")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Preparation loads/copies weights on CPU.
    prepare_assets(args.model_root, workers=args.workers, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
