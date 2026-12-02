"""AlignReact BH yield benchmark with the released pretrained condition GIN.

The reaction network is initialized from scratch for every split. Molecular
graphs are frozen inputs, not learned features; training sees only train labels.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import zipfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_json, sha256, write_json,
)
from src.util.artifacts import ROOT

REVISION = "0c6dc17615c42836cc779687b3400d6be73e0e9b"
YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
VARIANT = "pretrained_condition_gin_independent"
ARCHITECTURE = {"dim": 128, "heads": 8, "n_layer": 3, "dropout": .1,
                "local_heads": 4, "negative_slope": .2, "condition_dim": 300, "condition_layers": 5}
RUNTIME_FILES = (
    "model/block.py", "model/model.py", "model/layers/RAlign.py", "model/layers/GATconv.py",
    "model/layers/shared.py", "model/layers/ConditionAdapter.py", "model/layers/DualGAT.py",
    "model/layers/TransDec.py", "model/conditions/encoders.py", "model/conditions/pretrain_gnns.py",
    "model/conditions/SimpleGAT.py", "utils/Dataset.py", "utils/tensor_utils.py", "utils/chemistry_parse.py",
    "utils/graph_utils/graph_utils.py", "utils/graph_utils/pretrain_gnn_utils.py",
    "data_process_script/process_cn_yield.py",
)
IMPORT_CHANGES = {
    "from utils.tensor_utils import": "from models.alignreact.source.utils.tensor_utils import",
    "from ogb.utils.features import": "from models.alignreact.source.ogb_features import",
    "from ogb.graphproppred.mol_encoder import": "from models.alignreact.source.ogb_encoders import",
    "from .layers import DotMhAttn": "from models.alignreact.source.model.layers.shared import DotMhAttn",
    "from .layers import RAlignGATBlock, DualGATBlock, TransDecLayer":
        "from models.alignreact.source.model.layers.RAlign import RAlignGATBlock\n"
        "from models.alignreact.source.model.layers.DualGAT import DualGATBlock\n"
        "from models.alignreact.source.model.layers.TransDec import TransDecLayer",
    "from ..layers import SelfLoopGATConv, SparseEdgeUpdateLayer":
        "from models.alignreact.source.model.layers.GATconv import SelfLoopGATConv\n"
        "from models.alignreact.source.model.layers.shared import SparseEdgeUpdateLayer",
    "from .graph_utils import smiles2graph, pretrain_s2g":
        "from models.alignreact.source.utils.graph_utils.graph_utils import smiles2graph\n"
        "from models.alignreact.source.utils.graph_utils.pretrain_gnn_utils import smiles2graph as pretrain_s2g",
}
OGB_URL = "https://files.pythonhosted.org/packages/7e/95/e0770cf1ad9667492f56b732f44398ef2756d61df914e10d121a3cad013a/ogb-1.3.6-py3-none-any.whl"
OGB_SHA256 = "29ab84078c66a7846bf137c9be9545978616a053e734c032a2ff731d026bb5e9"
ASSET_FILES = ("bh_input_reference.json", "graphs.npz")


def build_network(**settings):
    from models.alignreact.source.model.block import RAlignEncoder
    from models.alignreact.source.model.model import CNYieldModel
    from models.alignreact.source.model.conditions.encoders import CNConditionEncoder
    from models.alignreact.source.model.conditions.pretrain_gnns import PretrainGIN

    c = {**ARCHITECTURE, **settings}
    conditions = {k: {"dim": c["condition_dim"], "heads": c["heads"]}
                  for k in ("ligand", "base", "additive", "catalyst")}
    encoder = RAlignEncoder(n_layer=c["n_layer"], emb_dim=c["dim"], edge_dim=c["dim"], heads=c["heads"],
        reac_batch_infos=conditions, prod_batch_infos={}, reac_num_keys={}, prod_num_keys={},
        dropout=c["dropout"], negative_slope=c["negative_slope"], update_last_edge=False)
    gin = PretrainGIN(num_layer=c["condition_layers"], emb_dim=c["condition_dim"], drop_ratio=c["dropout"])
    condition_encoder = CNConditionEncoder(c["condition_dim"], gin, mode="independent")
    return CNYieldModel(encoder, condition_encoder, dim=c["dim"], heads=c["heads"], dropout=c["dropout"])


def load_condition_pretrained(model, state):
    """Require every learned GIN tensor; tolerate only the replaced last BN buffers."""
    state = state.get("model", state)
    state = {k.removeprefix("gnn."): v for k, v in state.items()}
    gin = model.condition_encoder.gnn
    result = gin.load_state_dict(state, strict=False)
    last = gin.num_layer - 1
    allowed = {f"batch_norms.{last}.{key}" for key in ("running_mean", "running_var", "num_batches_tracked")}
    if result.missing_keys or set(result.unexpected_keys) - allowed:
        raise ValueError(f"Incomplete AlignReact pretrained condition encoder: {result}")
    return {"loaded_tensors": len(gin.state_dict()), "unused_last_batchnorm_buffers": result.unexpected_keys}


def save_graphs(path, graphs):
    import numpy as np

    arrays = {"n_graphs": np.asarray(len(graphs), dtype=np.int64)}
    for index, graph in enumerate(graphs):
        for key, value in graph.items():
            arrays[f"g{index}_{key}"] = np.asarray(value)
    np.savez_compressed(path, **arrays)


def load_graphs(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as arrays:
        graphs = [{} for _ in range(int(arrays["n_graphs"]))]
        for key in arrays.files:
            if key == "n_graphs":
                continue
            prefix, field = key.split("_", 1)
            value = arrays[key]
            graphs[int(prefix[1:])][field] = int(value) if field == "num_nodes" else value.copy()
    return graphs


def reaction_rows(reactions, reference, graphs, labels=None):
    """Translate common BH reaction strings into the author's aligned graph inputs."""
    if labels is not None and len(labels) != len(reactions):
        raise ValueError("AlignReact reactions/labels length mismatch")
    rows = []
    for index, text in enumerate(reactions):
        parts = text.split(">>")
        if len(parts) != 2 or len(parts[0].split(".")) != 6:
            raise ValueError("AlignReact BH expects six reactant/condition molecules followed by >>product")
        aryl, amine, catalyst, ligand, base, additive = parts[0].split(".")
        if (amine, catalyst) != (reference["amine"], reference["common_catalyst"]):
            raise ValueError("AlignReact BH fixed amine/catalyst differ from the prepared input reference")
        try:
            core = reference["cores"][aryl]
            if core["product"] != parts[1]:
                raise ValueError("AlignReact BH product does not match the prepared aryl halide")
            ids = core["graph_ids"] + [reference["conditions"][key]["graph_id"] for key in (ligand, base, additive)]
            ids += [reference["catalyst_graph"]]
        except KeyError as error:
            raise ValueError(f"Molecule absent from AlignReact's frozen BH input reference: {error}") from error
        rows.append(tuple(graphs[i] for i in ids) + (0. if labels is None else float(labels[index]),))
    return rows


def forward_batch(model, batch, device, architecture):
    from models.alignreact.source.utils.tensor_utils import generate_local_global_mask

    reac, prod, conditions = (graph.to(device) for graph in batch[:3])
    mask = generate_local_global_mask(reac, prod, 1, architecture["heads"], architecture["local_heads"])
    return model(reac, prod, conditions, cross_mask=mask)


def yield_loss(logits, labels):
    import torch

    target = torch.stack([labels, 100. - labels], dim=1) / 100.
    return torch.nn.functional.kl_div(torch.log_softmax(logits, dim=-1), target, reduction="batchmean")


def _assets(checkpoint, role):
    root = Path(checkpoint)
    config = read_json(root / "config.json")
    if config.get("model") != "alignreact" or config.get("variant") != VARIANT or config.get("role") != role:
        raise ValueError(f"Expected AlignReact {VARIANT} {role} assets: {root}")
    for name in ASSET_FILES + (("condition_gin.pth",) if role == "initialization" else ()):
        if sha256(root / name) != config[name + "_sha256"]:
            raise ValueError(f"AlignReact asset checksum mismatch: {root / name}")
    return config, read_json(root / "bh_input_reference.json"), load_graphs(root / "graphs.npz")


class Predictor:
    def __init__(self, checkpoint, *, device, batch_size, model=None):
        import torch

        self.root = Path(checkpoint)
        self.config, self.reference, self.graphs = _assets(self.root, "yield_finetuned")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device, self.batch_size = device, batch_size
        self.model = build_network(**self.config["architecture"]) if model is None else model
        if model is None:
            self.model.load_state_dict(torch.load(self.root / "pytorch_model.bin", map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.checkpoint_sha256 = sha256(self.root / "pytorch_model.bin")
        self.metadata = {"model": "alignreact", "variant": VARIANT, "revision": self.config["revision"],
            "architecture": self.config["architecture"], "atom_mapping": "official_BH_rule_based",
            "condition_order": ["ligand", "base", "additive", "catalyst"],
            "prediction": "softmax(logits)[:,0] * 100", "training": read_json(self.root / "benchmark.json")["training"]}

    def predict(self, reactions):
        import numpy as np
        import torch
        from torch.utils.data import DataLoader
        from models.alignreact.source.utils.Dataset import cn_colfn

        loader = DataLoader(reaction_rows(reactions, self.reference, self.graphs), batch_size=self.batch_size,
                            shuffle=False, collate_fn=cn_colfn)
        result = []
        self.model.eval()
        with torch.inference_mode():
            for batch in loader:
                logits = forward_batch(self.model, batch, self.device, self.config["architecture"])
                result.append((torch.softmax(logits, dim=-1)[:, 0] * 100.).cpu().numpy())
        return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


def create_predictor(checkpoint, train_data, *, device, batch_size):
    return Predictor(checkpoint, device=device, batch_size=batch_size)


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=200, train_batch_size=128, learning_rate=None, seed=42, split_identity=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from models.alignreact.source.utils.Dataset import cn_colfn

    root, output = Path(checkpoint), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output exists: {output}; choose a new --checkpoint-dir or --mode evaluate")
    if train_data is None or len(train_data.labels) < 2:
        raise ValueError("AlignReact needs at least two training rows")
    learning_rate = 5e-4 if learning_rate is None else learning_rate
    if min(epochs, train_batch_size, batch_size) < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch sizes and learning-rate must be positive")
    labels = np.asarray(train_data.labels, dtype=np.float32)
    if not np.isfinite(labels).all() or np.any((labels < 0) | (labels > 100)):
        raise ValueError("AlignReact training yields must be finite percentages in [0,100]")
    config, reference, graphs = _assets(root, "initialization")
    rows = reaction_rows(train_data.reactions, reference, graphs, labels)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_network(**config["architecture"])
    loading = load_condition_pretrained(model, torch.load(root / "condition_gin.pth", map_location="cpu", weights_only=True))
    model.to(device)
    loader = DataLoader(rows, batch_size=train_batch_size, shuffle=True, drop_last=False, collate_fn=cn_colfn,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = forward_batch(model, batch, device, config["architecture"])
            loss = yield_loss(logits, batch[-1].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite AlignReact training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch[-1])
        history.append(total / len(rows))
        print(f"[train] {output.name} epoch={epoch + 1}/{epochs} loss={history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "pytorch_model.bin")
    for name in ASSET_FILES:
        shutil.copyfile(root / name, output / name)
    write_json(output / "config.json", {**config, "role": "yield_finetuned"})
    training = {"initial_checkpoint": str(root.resolve()), "initial_checkpoint_sha256": sha256(root / "condition_gin.pth"),
        "reaction_network_initialization": "random_per_split", "condition_initialization": "official_masking_pretrained_GIN",
        "pretrained_loading": loading, "all_parameters_trainable": True, "epochs": epochs, "seed": seed,
        "train_batch_size": train_batch_size, "learning_rate": learning_rate, "optimizer": "torch.optim.Adam",
        "weight_decay": 0., "adam_epsilon": 1e-8, "scheduler": None, "gradient_clipping": None,
        "loss": "KL([yield,100-yield]/100 || softmax(logits)), batchmean", "loss_history": history,
        "drop_last": False, "checkpoint_selection": "final_fixed_epoch", "n_train": len(rows),
        "validation_used": False, "test_labels_used": False, "condition_forward_deduplicated": False}
    write_json(output / "benchmark.json", {"model": "alignreact", "split_identity": split_identity, "training": training})
    return Predictor(output, device=device, batch_size=batch_size, model=model)


def _prepare_graphs(frame, reactions):
    from rdkit import Chem
    from models.alignreact.source.data_process_script.process_cn_yield import generate_rxn_infos
    from models.alignreact.source.utils.Dataset import RAlignDatasetBase
    from models.alignreact.source.utils.graph_utils.pretrain_gnn_utils import smiles2graph

    official = generate_rxn_infos(frame.drop_duplicates("Aryl halide").copy())
    mapped = dict(zip(official["Aryl halide"], official["mapped_rxn"]))
    catalyst = official["catalyst"].iloc[0]
    graphs, raw_ids = [], {}

    def add(graph):
        graphs.append(graph)
        return len(graphs) - 1

    def condition(raw):
        if raw not in raw_ids:
            raw_ids[raw] = add(smiles2graph(raw))
        return {"raw_smiles": raw, "graph_id": raw_ids[raw]}

    def canonical(text):
        mol = Chem.MolFromSmiles(text)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(mol)

    first = reactions[0].split(">>")[0].split(".")
    reference = {"version": 1, "contains_labels": False, "amine": first[1], "common_catalyst": first[2],
                 "official_catalyst": catalyst, "cores": {}, "conditions": {}}
    for (_, row), text in zip(frame.iterrows(), reactions):
        components, product = text.split(">>")
        aryl, amine, common_catalyst, ligand, base, additive = components.split(".")
        if (amine, common_catalyst) != (reference["amine"], reference["common_catalyst"]):
            raise ValueError("BH fixed components changed")
        if aryl not in reference["cores"]:
            reaction = mapped[row["Aryl halide"]]
            if canonical(reaction.split(">>")[1]) != canonical(product):
                raise ValueError("AlignReact rule-based mapping product differs from common BH product")
            reac, prod = RAlignDatasetBase([reaction]).get_aligned_graphs(0)
            if int(reac["isprod"].sum()) != prod["num_nodes"]:
                raise ValueError("Broken AlignReact atom correspondence")
            reference["cores"][aryl] = {"product": product, "mapped_rxn": reaction,
                                          "graph_ids": [add(reac), add(prod)]}
        for common, column in zip((ligand, base, additive), ("Ligand", "Base", "Additive")):
            raw = row[column]
            if common in reference["conditions"] and reference["conditions"][common]["raw_smiles"] != raw:
                raise ValueError("BH condition key maps to multiple original condition strings")
            reference["conditions"][common] = condition(raw)
    reference["catalyst_graph"] = condition(catalyst)["graph_id"]
    reaction_rows(reactions, reference, graphs)  # Validate every input, without labels.
    return reference, graphs


def prepare_assets(model_root, *, repeats=5, seed=42):
    import pandas as pd

    root = Path(model_root)
    src, pretrained, data = root / "source", root / "pretrained/condition_gin", root / "data/Buchwald-Hartwig"
    for directory in (src, pretrained, data):
        directory.mkdir(parents=True, exist_ok=True)
    provenance_path = root / "provenance.json"
    previous = read_json(provenance_path).get("downloads", {}) if provenance_path.exists() else {}
    downloads = {}

    def fetch(url, path):
        key = path.relative_to(root).as_posix()
        downloads[key] = download_file(url, path, previous.get(key))

    base = f"https://raw.githubusercontent.com/zengkaipeng/AlignReact-Release/{REVISION}/"
    for name in (*RUNTIME_FILES, "readme.md", "LICENSE", "train_cn_full.py", "utils/data_utils.py",
                 "utils/training/training.py", "condition_config/cn/cn_config_pretrain_sep.json"):
        original = src / "upstream" / name
        fetch(base + name, original)
        if name in RUNTIME_FILES:
            text = original.read_text()
            for old, new in IMPORT_CHANGES.items():
                text = text.replace(old, new)
            target = src / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    # Vendor only OGB's two feature/embedding modules, with its license. No OGB
    # datasets or package-level imports are needed by the official architecture.
    with tempfile.TemporaryDirectory(prefix="ndp-alignreact-ogb-") as temporary:
        wheel = Path(temporary) / "ogb.whl"
        download_file(OGB_URL, wheel)
        if sha256(wheel) != OGB_SHA256:
            raise ValueError("OGB 1.3.6 wheel checksum mismatch")
        with zipfile.ZipFile(wheel) as archive:
            for member, target in (("ogb/utils/features.py", "ogb_features.py"),
                ("ogb/graphproppred/mol_encoder.py", "ogb_encoders.py"),
                ("ogb-1.3.6.dist-info/LICENSE", "OGB_LICENSE")):
                text = archive.read(member).decode()
                for old, new in IMPORT_CHANGES.items():
                    text = text.replace(old, new)
                (src / target).write_text(text)
    fetch(base + "condition_config/masking.pth", pretrained / "condition_gin.pth")
    yields_base = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    workbook = data / "Dreher_and_Doyle_input_data.xlsx"
    fetch(yields_base + "data/Buchwald-Hartwig/" + workbook.name, workbook)
    fetch(yields_base + "rxn_yields/data.py", src / "rxn_yields_data.py")
    fetch(yields_base + "LICENSE", src / "RXN_YIELDS_LICENSE")
    frozen = src / "bh_smiles_reference.json"
    # Shared frozen RDKit strings keep row identities identical across models.
    common = read_json(ROOT / "models/yieldbert/source/bh_smiles_reference.json")
    if sha256(workbook) != common["source_workbook_sha256"] or sha256(src / "rxn_yields_data.py") != common["builder_sha256"]:
        raise ValueError("BH workbook/builder differ from the common frozen reference")
    if frozen.resolve() != (ROOT / "models/yieldbert/source/bh_smiles_reference.json").resolve():
        shutil.copyfile(ROOT / "models/yieldbert/source/bh_smiles_reference.json", frozen)
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    if len(frame) != 3955:
        raise ValueError("Expected all 3955 BH reactions")
    reactions = build_official_reactions(frame, common)
    reference, graphs = _prepare_graphs(frame, reactions)
    write_json(pretrained / "bh_input_reference.json", reference)
    save_graphs(pretrained / "graphs.npz", graphs)
    write_json(pretrained / "config.json", {"version": 1, "model": "alignreact", "variant": VARIANT,
        "role": "initialization", "revision": REVISION, "architecture": ARCHITECTURE,
        **{name + "_sha256": sha256(pretrained / name) for name in (*ASSET_FILES, "condition_gin.pth")}})
    import torch
    network = build_network()
    loading = load_condition_pretrained(network, torch.load(pretrained / "condition_gin.pth", map_location="cpu", weights_only=True))
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01", "sha256": sha256(workbook),
              "yield_units": "percent", "reaction_reference": "../../source/bh_smiles_reference.json",
              "reaction_reference_sha256": sha256(frozen)}
    paths = generate_random_splits(data, source, len(frame), repeats=repeats, seed=seed, dataset="buchwald_hartwig_ahneman")
    write_json(provenance_path, {"version": 1, "revision": REVISION, "repository": "https://github.com/zengkaipeng/AlignReact-Release",
        "paper": "https://doi.org/10.1186/s13321-026-01201-w", "variant": VARIANT,
        "downloads": downloads, "ogb": {"version": "1.3.6", "wheel_url": OGB_URL, "sha256": OGB_SHA256},
        "pretrained_loading": loading, "inputs": {"n_rows": len(reactions), "n_cores": len(reference["cores"]),
            "n_graphs": len(graphs), "contains_labels": False, "atom_mapping": "official_BH_rule_based"},
        "runtime_sha256": {name: sha256(src / name) for name in (*RUNTIME_FILES, "ogb_features.py", "ogb_encoders.py")},
        "adaptations": ["Namespace imports only in official model/data computations; OGB two modules vendored with license",
            "Cache unchanged graph inputs without labels; preserve per-row condition batching for BatchNorm/dropout",
            "Reaction network randomly initialized for every split; released masking-pretrained condition GIN fully trainable",
            "Common seed42 random index splits; final fixed epoch with no validation/test-based checkpoint selection"]})
    print(f"Prepared AlignReact: {len(paths)} ratio JSONs / {len(paths) * repeats} runs; {len(graphs)} label-free graphs", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--model-root", default=str(ROOT / "models/alignreact"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.repeats < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("repeats must be positive and split seeds must fit in uint32")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    prepare_assets(args.model_root, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
