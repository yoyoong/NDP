"""UA-GNN assets, split-wise training and MC-dropout yield prediction.

The network follows seokhokang/reaction_yield_nn (Apache-2.0). NNConv and
Set2Set are expressed with PyTorch operations so CUDA use does not depend on a
legacy DGL binary. Official frozen BH graph features avoid RDKit version drift.
No torch import occurs until the task has configured CUDA visibility.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_json, sha256, write_json,
)
from src.util.artifacts import ROOT, local_path

REVISION = "4cef5d5982b39525ab06846b054618a9f5fbb46b"
UPSTREAM = "https://github.com/seokhokang/reaction_yield_nn"
YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
ARCHITECTURE = {"node_in_feats": 43, "edge_in_feats": 8, "hidden_feats": 64,
                "readout_feats": 1024, "predict_hidden_feats": 512,
                "message_steps": 3, "set2set_steps": 3, "dropout": 0.1}


def reaction_molecules(reaction):
    """Apply the upstream '~' to '-' conversion, retaining component order."""
    parts = reaction.replace("~", "-").split(">")
    if len(parts) != 3 or not parts[0] or not parts[2]:
        raise ValueError(f"Invalid reaction SMILES: {reaction!r}")
    reactants = parts[0].split(".") + (parts[1].split(".") if parts[1] else [])
    products = parts[2].split(".")
    if len(products) != 1 or any(not item for item in reactants):
        raise ValueError("UA-GNN requires nonempty reactants and exactly one product molecule")
    return reactants, products


def compile_graph_cache(upstream_path, destination):
    """Extract a label-free unique molecule catalog from official BH graph data."""
    import numpy as np

    molecules = {}
    with np.load(upstream_path, allow_pickle=True) as data:
        reactions = data["reaction"][0]["rsmi"]
        for side, key in ((0, "rmol"), (1, "pmol")):
            slots = data[key]
            node_ptrs = [np.r_[0, np.cumsum(slot["n_node"])] for slot in slots]
            edge_ptrs = [np.r_[0, np.cumsum(slot["n_edge"])] for slot in slots]
            for row, reaction in enumerate(reactions):
                for position, smiles in enumerate(reaction_molecules(reaction)[side]):
                    slot = slots[position]
                    ns, ne = node_ptrs[position][row:row + 2]
                    es, ee = edge_ptrs[position][row:row + 2]
                    graph = {"node_attr": slot["node_attr"][ns:ne],
                             "edge_attr": slot["edge_attr"][es:ee],
                             "src": slot["src"][es:ee], "dst": slot["dst"][es:ee]}
                    if smiles in molecules:
                        if any(not np.array_equal(graph[k], molecules[smiles][k]) for k in graph):
                            raise ValueError(f"Inconsistent upstream features for {smiles}")
                    else:
                        molecules[smiles] = graph
    names = sorted(molecules)
    values = [molecules[name] for name in names]
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, smiles=np.asarray(names),
        node_ptr=np.r_[0, np.cumsum([len(g["node_attr"]) for g in values])],
        edge_ptr=np.r_[0, np.cumsum([len(g["edge_attr"]) for g in values])],
        **{key: np.concatenate([g[key] for g in values]) for key in values[0]})
    return len(names)


def load_graph_cache(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        catalog = {}
        for i, smiles in enumerate(data["smiles"]):
            ns, ne = data["node_ptr"][i:i + 2]
            es, ee = data["edge_ptr"][i:i + 2]
            catalog[str(smiles)] = {"node_attr": data["node_attr"][ns:ne].copy(),
                                   **{key: data[key][es:ee].copy() for key in ("edge_attr", "src", "dst")}}
    return catalog


def graph_bank(catalog, reactions, device):
    """Batch unique molecules and retain multiplicity in reaction index tensors.

    There is no dropout or batch normalization in the MPNN, so encoding repeated
    molecules once is equivalent to encoding every copy separately, including
    gradients. All optimization batches recompute the molecular representations.
    """
    import numpy as np
    import torch

    components = [reaction_molecules(text) for text in reactions]
    names = sorted({name for reactants, products in components for name in reactants + products})
    unknown = set(names) - catalog.keys()
    if unknown:
        raise ValueError("UA-GNN's frozen BH graph catalog does not contain molecule(s): "
                         + ", ".join(sorted(unknown)) + "; use the prepared Buchwald-Hartwig source")
    ids = {name: i for i, name in enumerate(names)}
    values = [catalog[name] for name in names]
    counts = [len(g["node_attr"]) for g in values]
    if not values or min(counts) < 1:
        raise ValueError("UA-GNN needs nonempty molecular graphs")
    offsets = np.r_[0, np.cumsum(counts)]
    bank = {"node_attr": torch.as_tensor(np.concatenate([g["node_attr"] for g in values]),
                                         dtype=torch.float32, device=device),
            "edge_attr": torch.as_tensor(np.concatenate([g["edge_attr"] for g in values]),
                                         dtype=torch.float32, device=device),
            "graph_id": torch.repeat_interleave(torch.arange(len(values), device=device),
                                                 torch.tensor(counts, device=device)),
            "n_graphs": len(values)}
    for key in ("src", "dst"):
        bank[key] = torch.as_tensor(np.concatenate([g[key] + offset for g, offset in zip(values, offsets)]),
                                    dtype=torch.long, device=device)
    reactant_ids = torch.full((len(reactions), max(len(r) for r, _ in components)), -1,
                              dtype=torch.long, device=device)
    for i, (reactants, _) in enumerate(components):
        reactant_ids[i, :len(reactants)] = torch.tensor([ids[name] for name in reactants], device=device)
    product_ids = torch.tensor([ids[p[0]] for _, p in components], dtype=torch.long, device=device)
    return bank, reactant_ids, product_ids


def build_network(**settings):
    """Construct the upstream parameter layout using native PyTorch graph ops."""
    import torch
    from torch import nn

    c = {**ARCHITECTURE, **settings}
    hidden = c["hidden_feats"]

    class EdgeConvolution(nn.Module):
        def __init__(self):
            super().__init__()
            self.edge_func = nn.Linear(c["edge_in_feats"], hidden * hidden)
            self.bias = nn.Parameter(torch.zeros(hidden))

        def forward(self, bank, nodes):
            weights = self.edge_func(bank["edge_attr"]).view(-1, hidden, hidden)
            messages = torch.bmm(nodes[bank["src"]].unsqueeze(1), weights).squeeze(1)
            return nodes.new_zeros(nodes.shape).index_add(0, bank["dst"], messages) + self.bias

    class SetReadout(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4 * hidden, 2 * hidden, 1)
            # DGL Set2Set resets this LSTM again in its constructor.
            self.lstm.reset_parameters()

        def forward(self, bank, nodes):
            count, index = bank["n_graphs"], bank["graph_id"]
            state = (nodes.new_zeros(1, count, 2 * hidden), nodes.new_zeros(1, count, 2 * hidden))
            query_readout = nodes.new_zeros(count, 4 * hidden)
            for _ in range(c["set2set_steps"]):
                query, state = self.lstm(query_readout.unsqueeze(0), state)
                query = query.squeeze(0)
                score = (nodes * query[index]).sum(-1)
                maximum = score.new_full((count,), -torch.inf).scatter_reduce(
                    0, index, score.detach(), reduce="amax", include_self=True)
                weight = (score - maximum[index]).exp()
                denominator = weight.new_zeros(count).index_add(0, index, weight)
                weight = weight / denominator[index]
                readout = nodes.new_zeros(count, 2 * hidden).index_add(0, index, nodes * weight[:, None])
                query_readout = torch.cat([query, readout], dim=1)
            return query_readout

    class MPNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.project_node_feats = nn.Sequential(nn.Linear(c["node_in_feats"], hidden), nn.ReLU())
            self.gnn_layer = EdgeConvolution()
            self.gru = nn.GRU(hidden, hidden)
            self.readout = SetReadout()
            self.sparsify = nn.Sequential(nn.Linear(4 * hidden, c["readout_feats"]), nn.PReLU())

        def forward(self, bank):
            initial = self.project_node_feats(bank["node_attr"])
            nodes, state = initial, initial.unsqueeze(0)
            for _ in range(c["message_steps"]):
                message = self.gnn_layer(bank, nodes).relu().unsqueeze(0)
                nodes, state = self.gru(message, state)
                nodes = nodes.squeeze(0)
            return self.sparsify(self.readout(bank, torch.cat([initial, nodes], dim=1)))

    class ReactionMPNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.mpnn = MPNN()
            width = c["predict_hidden_feats"]
            self.predict = nn.Sequential(
                nn.Linear(2 * c["readout_feats"], width), nn.PReLU(), nn.Dropout(c["dropout"]),
                nn.Linear(width, width), nn.PReLU(), nn.Dropout(c["dropout"]), nn.Linear(width, 2))

        def reaction_features(self, molecular, reactants, products):
            selected = molecular[reactants.clamp_min(0)] * (reactants >= 0).unsqueeze(-1)
            return torch.cat([selected.sum(1), molecular[products]], dim=1)

        def forward(self, bank, reactants, products):
            output = self.predict(self.reaction_features(self.mpnn(bank), reactants, products))
            return output[:, 0], output[:, 1]

    return ReactionMPNN()


def _assets(checkpoint):
    root = Path(checkpoint)
    config = read_json(root / "config.json")
    if config.get("model") != "ua_gnn" or config.get("version") != 1:
        raise ValueError(f"Not a UA-GNN asset/checkpoint directory: {root}")
    cache = root / config["graph_cache"]
    if sha256(cache) != config["graph_cache_sha256"]:
        raise ValueError(f"UA-GNN molecular graph cache checksum mismatch: {cache}")
    return config, cache


def create_predictor(checkpoint, train_data, *, device, batch_size=128):
    return UAGNNPredictor(checkpoint, device=device, batch_size=batch_size)


class UAGNNPredictor:
    def __init__(self, checkpoint, *, device, batch_size=128):
        import numpy as np
        import torch

        self.device, self.batch_size = device, batch_size
        root = Path(checkpoint)
        self.config, cache = _assets(root)
        metadata = read_json(root / "benchmark.json")
        if metadata.get("model") != "ua_gnn":
            raise ValueError("Checkpoint metadata is not for UA-GNN")
        transform = metadata["label_transform"]
        self.mean, self.std = float(transform["mean"]), float(transform["std"])
        if transform.get("type") != "standardize" or not np.isfinite([self.mean, self.std]).all() or self.std <= 0:
            raise ValueError("Invalid UA-GNN training-label transform")
        self.model = build_network(**self.config["architecture"]).to(device)
        self.model.load_state_dict(torch.load(root / "pytorch_model.bin", map_location=device, weights_only=True), strict=True)
        self.model.eval()
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.train()
        self.catalog = load_graph_cache(cache)
        self.checkpoint_sha256 = sha256(root / "pytorch_model.bin")
        self.metadata = {"implementation": "native_pytorch_equivalent_to_upstream_dgl",
                         "upstream_revision": REVISION, "label_mean": self.mean, "label_std": self.std,
                         "label_std_ddof": 0, "graph_cache_sha256": self.config["graph_cache_sha256"],
                         "mc_dropout_passes": self.config["mc_dropout_passes"],
                         "prediction_seed": metadata["training"]["seed"],
                         "split_identity": metadata.get("split_identity"), "training": metadata["training"]}

    def predict(self, reactions):
        import numpy as np
        import torch

        bank, reactants, products = graph_bank(self.catalog, reactions, self.device)
        device = torch.device(self.device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        result = []
        # Seed MC draws independently from training and restore the caller's RNG.
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.random.default_generator.manual_seed(self.metadata["prediction_seed"])
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(self.metadata["prediction_seed"])
            # Dropout occurs only in the FNN. The deterministic graph encoder can
            # be evaluated once while retaining the official stochastic FNN passes.
            features = self.model.reaction_features(self.model.mpnn(bank), reactants, products)
            for start in range(0, len(reactions), self.batch_size):
                batch = features[start:start + self.batch_size]
                draws = [self.model.predict(batch)[:, 0] for _ in range(self.config["mc_dropout_passes"])]
                result.append(torch.stack(draws).mean(0).cpu().numpy().astype(np.float64))
        return np.concatenate(result) * self.std + self.mean


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=500, train_batch_size=128, learning_rate=None, seed=42,
                    split_identity=None):
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    root, output = Path(checkpoint), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output exists: {output}; use a new --checkpoint-dir or --mode evaluate")
    if (root / "benchmark.json").exists():
        raise ValueError("UA-GNN train-eval starts from scratch; pass models/ua_gnn initialization assets")
    config, cache = _assets(root)
    if train_data is None or len(train_data.labels) < 2 or min(epochs, train_batch_size, batch_size) < 1:
        raise ValueError("Need at least two training rows and positive epochs/batch sizes")
    learning_rate = 1e-3 if learning_rate is None else learning_rate
    if learning_rate <= 0:
        raise ValueError("learning-rate must be positive")
    mean, std = float(np.mean(train_data.labels)), float(np.std(train_data.labels, ddof=0))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Training-label population std must be finite and positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    catalog = load_graph_cache(cache)
    bank, reactants, products = graph_bank(catalog, train_data.reactions, device)
    model = build_network(**config["architecture"]).to(device)
    labels = (torch.tensor(train_data.labels, dtype=torch.float32, device=device) - mean) / std
    effective_batch = min(train_batch_size, len(train_data.labels))
    loader = DataLoader(TensorDataset(torch.arange(len(labels))), batch_size=effective_batch,
                        shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[400, 450], gamma=0.1)
    history, rates = [], []
    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        rates.append(optimizer.param_groups[0]["lr"])
        for (positions,) in loader:
            positions = positions.to(device)
            prediction, logvar = model(bank, reactants[positions], products[positions])
            error = (prediction - labels[positions]).square()
            loss = 0.9 * error.mean() + 0.1 * (error * torch.exp(-logvar) + logvar).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite UA-GNN training loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(positions)
            count += len(positions)
        history.append(total / count)
        scheduler.step()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"[train] {output.name} epoch={epoch + 1}/{epochs} "
                  f"lr={rates[-1]:.6g} loss={history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "pytorch_model.bin")
    shutil.copyfile(cache, output / "molecule_graphs.npz")
    write_json(output / "config.json", {**config, "graph_cache": "molecule_graphs.npz"})
    training = {"initialization": "random_from_scratch", "recipe": "ua_gnn_kwon2022",
                "upstream_revision": REVISION, "initial_config_sha256": sha256(root / "config.json"),
                "epochs": epochs, "seed": seed, "train_batch_size": train_batch_size,
                "effective_train_batch_size": effective_batch, "drop_last": True,
                "n_train": len(labels), "n_seen_per_epoch": count, "optimizer": "torch.optim.Adam",
                "learning_rate": learning_rate, "weight_decay": 1e-5, "loss_lambda": 0.1,
                "scheduler": "MultiStepLR", "milestones": [400, 450], "gamma": 0.1,
                "epoch_learning_rates": rates, "epoch_train_loss": history, "selection": "final_fixed_epoch"}
    write_json(output / "benchmark.json", {"version": 1, "model": "ua_gnn", "yield_units": "percent",
        "split_identity": split_identity, "training": training,
        "label_transform": {"type": "standardize", "mean": mean, "std": std, "std_ddof": 0}})
    del model, optimizer, scheduler, bank, reactants, products, labels, loss, prediction, logvar, error
    return create_predictor(output, None, device=device, batch_size=batch_size)


def prepare_assets(root, *, workers=4, repeats=5, seed=42):
    """Save pinned sources, a frozen feature catalog and six index collections."""
    import numpy as np
    import pandas as pd

    root = local_path(root)
    upstream = f"https://raw.githubusercontent.com/seokhokang/reaction_yield_nn/{REVISION}/"
    yields = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    data_dir = root / "data/Buchwald-Hartwig"
    jobs = [(upstream + name, root / "source" / name)
            for name in ["README.md", "LICENSE", "model.py", "dataset.py", "util.py", "run_code.py", "data/get_data.py"]]
    jobs += [(upstream + "data/dataset_1_0.npz", data_dir / "upstream_graphs.npz"),
             (yields + "data/Buchwald-Hartwig/Dreher_and_Doyle_input_data.xlsx",
              data_dir / "Dreher_and_Doyle_input_data.xlsx"),
             (yields + "rxn_yields/data.py", root / "source/rxn_yields_data.py")]
    dgl = "https://raw.githubusercontent.com/dmlc/dgl/v1.1.3/"
    jobs += [(dgl + path, root / "source" / name) for path, name in [
        ("python/dgl/nn/pytorch/conv/nnconv.py", "dgl_nnconv_v1.1.3.py"),
        ("python/dgl/nn/pytorch/glob.py", "dgl_glob_v1.1.3.py"),
        ("LICENSE", "dgl_LICENSE")]]
    provenance = root / "provenance.json"
    previous = read_json(provenance).get("files", {}) if provenance.exists() else {}
    def fetch(job):
        url, path = job
        relative = path.relative_to(root).as_posix()
        record = download_file(url, path, previous.get(relative))
        print(f"[asset] {relative}", flush=True)
        return relative, record
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = dict(pool.map(fetch, jobs))
    reference_path = ROOT / "models/yieldbert/source/bh_smiles_reference.json"
    reference = read_json(reference_path)
    workbook = data_dir / "Dreher_and_Doyle_input_data.xlsx"
    if (reference["source_workbook_sha256"] != sha256(workbook)
            or reference["builder_sha256"] != sha256(root / "source/rxn_yields_data.py")):
        raise ValueError("Frozen BH chemistry reference does not match the source workbook/builder")
    frozen = root / "source/bh_smiles_reference.json"
    shutil.copyfile(reference_path, frozen)
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    reactions = build_official_reactions(frame, reference)
    with np.load(data_dir / "upstream_graphs.npz", allow_pickle=True) as data:
        source = data["reaction"][0]
        labels = dict(zip(source["rsmi"], source["yld"]))
    if (len(frame) != 3955 or len(labels) != 3955
            or set(labels) != {text.replace("~", "-") for text in reactions}
            or not np.allclose([labels[text.replace("~", "-")] for text in reactions], frame["Output"],
                               rtol=0, atol=1e-5)):
        raise ValueError("Official UA-GNN BH graph data does not match the complete fixed source table")
    cache = data_dir / "molecule_graphs.npz"
    n_molecules = compile_graph_cache(data_dir / "upstream_graphs.npz", cache)
    write_json(root / "config.json", {"version": 1, "model": "ua_gnn", "architecture": ARCHITECTURE,
        "graph_cache": cache.relative_to(root).as_posix(), "graph_cache_sha256": sha256(cache),
        "mc_dropout_passes": 30, "upstream_revision": REVISION})
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01",
              "sha256": sha256(workbook), "yield_units": "percent",
              "reaction_reference": "../../source/bh_smiles_reference.json",
              "reaction_reference_sha256": sha256(frozen)}
    paths = generate_random_splits(data_dir, source, len(frame), repeats=repeats, seed=seed,
                                   dataset="buchwald_hartwig_ahneman")
    write_json(provenance, {"version": 1,
        "repositories": {"ua_gnn": {"url": UPSTREAM, "revision": REVISION},
                         "rxn_yields": {"url": "https://github.com/rxn4chemistry/rxn_yields", "revision": YIELDS_REVISION},
                         "dgl_reference": {"url": "https://github.com/dmlc/dgl", "revision": "v1.1.3"}},
        "files": files, "chemistry_reference": {"path": frozen.relative_to(root).as_posix(), "sha256": sha256(frozen)},
        "feature_catalog": {"path": cache.relative_to(root).as_posix(), "sha256": sha256(cache),
                            "n_molecules": n_molecules, "contains_labels": False},
        "data_alignment": "All 3955 official reaction strings and yields matched by reaction identity",
        "adaptations": ["Native PyTorch NNConv and Set2Set with upstream state-dict names",
                        "Unique-molecule batching, with multiplicity preserved in reactions",
                        "Deterministic GNN features reused across MC-dropout FNN passes"]})
    print(f"Prepared UA-GNN: {len(paths)} ratio JSONs / {repeats * len(paths)} runs, "
          f"{n_molecules} unique molecular graphs; no pretrained weights required", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--model-root", default=str(ROOT / "models/ua_gnn"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("workers/repeats must be positive and split seeds must fit in uint32")
    prepare_assets(args.model_root, workers=args.workers, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
