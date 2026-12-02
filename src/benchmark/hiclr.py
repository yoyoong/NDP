"""HiCLR BH benchmark: official pretrained backbone, full fine-tuning.

This explicitly supported variant merges the released BH reactants and conditions
into the decoder SMILES. It is not the paper's unreleased condition-adapter model.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
from types import SimpleNamespace
import zipfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_json, sha256, write_json,
)
from src.util.artifacts import ROOT, local_path

REVISION = "ff6d6e773f280cbb01bc34b886380ff9f0cae8bc"
YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
VARIANT = "full_finetuning_conditions_in_smiles"
ARCHITECTURE = {"encoder_num_layers": 4, "decoder_num_layers": 4, "d_model": 256,
                "heads": 8, "d_ff": 2048, "dropout": 0., "decoder_hidden_size": [512, 256]}
ARCHIVES = {"checkpoint.zip": "9ce49d50f14b99e4373249fdd5d88e73",
            "data.zip": "45b980cd4fbe94cd29ed2ef50ed26339"}
TRANSFORMER_FILES = ("model.py", "embedding.py", "encoder.py", "decoder.py", "module.py", "petl_factory.py")
REFERENCE_FILES = {"README.md": "upstream_README.md", "args_parse.py": "upstream_args_parse.py",
    "finetune_yield_reg.py": "upstream_finetune_yield_reg.py", "utils/build_utils.py": "upstream_build_utils.py",
    "utils/dataset_hierar.py": "upstream_dataset_hierar.py", "utils/smiles_utils.py": "upstream_smiles_utils.py",
    "extract_rxn_fps.py": "upstream_extract_rxn_fps.py"}


def build_network(vocab, **settings):
    import torch
    from torch import nn
    from models.hiclr.source.transformer.model import MolecularTransformer, MLP

    c = {**ARCHITECTURE, **settings}
    args = SimpleNamespace(ffn_mode="none", ffn_option="none", attn_mode="none", attn_bn=32, attn_dim=32)

    class HiCLRYieldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = MolecularTransformer(args, c["encoder_num_layers"], c["decoder_num_layers"],
                c["d_model"], c["heads"], c["d_ff"], c["dropout"], len(vocab["src"]), len(vocab["tgt"]),
                shared_vocab=True, src_pad_idx=vocab["src"].index("<pad>"), tgt_pad_idx=vocab["tgt"].index("<pad>"))
            self.decoder = MLP([2 * c["d_model"], *c["decoder_hidden_size"], 1], dropout=c["dropout"])

        def forward(self, src, tgt):
            product, precursors = self.encoder.extract_reaction_fp(src, tgt)
            return self.decoder(torch.cat([product, precursors], dim=-1)).reshape(-1)

    return HiCLRYieldModel()


def load_pretrained(model, state):
    """Allow only deterministic buffers and the upstream unused prompt to differ."""
    import torch

    for name in ("embedding_tgt.token.weight", "encoder.embeddings.token.weight", "decoder.embeddings.token.weight"):
        if not torch.equal(state["embedding_src.token.weight"], state[name]):
            raise ValueError("HiCLR pretrained shared-embedding aliases disagree")
    filtered = {key: value for key, value in state.items()
                if ".position." not in key and not key.endswith(".mask")}
    result = model.encoder.load_state_dict(filtered, strict=False)
    allowed = {name for name in model.encoder.state_dict() if ".position." in name or name.endswith(".mask")}
    # Added to the public code after this checkpoint; never read without prompts.
    allowed.add("encoder.prompt_embeddings.weight")
    if result.unexpected_keys or set(result.missing_keys) - allowed:
        raise ValueError(f"Incomplete HiCLR pretrained backbone: {result}")
    return {"n_loaded_tensors": len(filtered), "regenerated_or_unused": result.missing_keys}


def reaction_components(reaction):
    parts = reaction.split(">>")
    if len(parts) != 2 or len(parts[0].split(".")) != 6 or not parts[1] or "." in parts[1]:
        raise ValueError("HiCLR BH expects six common reactant/condition molecules followed by >>product")
    return parts[0].split(".") + [parts[1]]


def encode_reactions(reactions, vocab, reference):
    """Official product/precursor special tokens, canonicalization and token IDs."""
    from models.hiclr.source.smiles import smi_tokenizer

    src_stoi = {text: i for i, text in enumerate(vocab["src"])}
    tgt_stoi = {text: i for i, text in enumerate(vocab["tgt"])}
    encoded, unknown = [], 0
    for reaction in reactions:
        components = reaction_components(reaction)
        try:
            # The author's BH inputs omit the fixed Pd precatalyst, include DMSO,
            # and contain aryl halide, amine, additive, ligand and base.
            selected = [reference["component_smiles"][components[i]] for i in (0, 1, 3, 4, 5)]
            product = reference["product_smiles"][components[6]]
        except KeyError as error:
            raise ValueError(f"Molecule absent from HiCLR's frozen BH input reference: {error}") from error
        precursors = ".".join(sorted(selected + [reference["solvent"]], key=lambda text: (len(text), text)))
        src = [src_stoi["<UNK>"]] + [src_stoi.get(t, src_stoi["<unk>"]) for t in smi_tokenizer(product)]
        tgt = [tgt_stoi["<sos>"]] + [tgt_stoi.get(t, tgt_stoi["<unk>"]) for t in smi_tokenizer(precursors)] + [tgt_stoi["<eos>"]]
        if max(len(src), len(tgt)) > 512:
            raise ValueError("HiCLR input exceeds the released downstream 512-position embedding limit")
        unknown += src.count(src_stoi["<unk>"]) + tgt.count(tgt_stoi["<unk>"])
        encoded.append((src, tgt))
    return encoded, {"n_unknown_tokens": unknown, "n_truncated_inputs": 0}


def collate(rows):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    src, tgt, labels = zip(*rows)
    return (pad_sequence([torch.tensor(x, dtype=torch.long) for x in src], padding_value=1),
            pad_sequence([torch.tensor(x, dtype=torch.long) for x in tgt], padding_value=1),
            torch.tensor(labels, dtype=torch.float32))


def _assets(checkpoint, role):
    root = Path(checkpoint)
    config = read_json(root / "config.json")
    if (config.get("model") != "hiclr" or config.get("variant") != VARIANT or config.get("role") != role):
        raise ValueError(f"Expected HiCLR {VARIANT} {role} assets: {root}")
    vocab = read_json(root / "vocab.json")
    if vocab["src"] != vocab["tgt"] or vocab["src"].index("<pad>") != 1:
        raise ValueError("HiCLR requires the released shared vocabulary with pad index 1")
    for name in ("vocab.json", "bh_input_reference.json"):
        if sha256(root / name) != config[name + "_sha256"]:
            raise ValueError(f"HiCLR asset checksum mismatch: {root / name}")
    return config, vocab, read_json(root / "bh_input_reference.json")


class Predictor:
    def __init__(self, checkpoint, *, device, batch_size):
        import torch

        self.root = Path(checkpoint)
        self.config, self.vocab, self.reference = _assets(self.root, "yield_finetuned")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device, self.batch_size = device, batch_size
        self.model = build_network(self.vocab, **self.config["architecture"])
        self.model.load_state_dict(torch.load(self.root / "pytorch_model.bin", map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.checkpoint_sha256 = sha256(self.root / "pytorch_model.bin")
        self.metadata = {"model": "hiclr", "variant": VARIANT, "paper_condition_adapter": False,
            "revision": self.config["revision"], "architecture": self.config["architecture"],
            "label_transform": {"type": "fraction", "scale": 100.},
            "training": read_json(self.root / "benchmark.json").get("training", {})}

    def predict(self, reactions):
        import numpy as np
        import torch
        from torch.utils.data import DataLoader

        tokens, statistics = encode_reactions(reactions, self.vocab, self.reference)
        self.metadata["input_statistics"] = statistics
        loader = DataLoader([(src, tgt, 0.) for src, tgt in tokens], batch_size=self.batch_size, collate_fn=collate)
        result = []
        self.model.eval()
        with torch.inference_mode():
            for src, tgt, _ in loader:
                values = self.model(src.to(self.device), tgt.to(self.device))
                result.append(values.cpu().numpy() * 100.)
        return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


def create_predictor(checkpoint, train_data, *, device, batch_size):
    return Predictor(checkpoint, device=device, batch_size=batch_size)


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=200, train_batch_size=32, learning_rate=None, seed=42, split_identity=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    root, output = Path(checkpoint), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output exists: {output}; choose a new --checkpoint-dir or --mode evaluate")
    if train_data is None or len(train_data.labels) < 2:
        raise ValueError("HiCLR needs at least two training rows")
    learning_rate = 1e-3 if learning_rate is None else learning_rate
    if min(epochs, train_batch_size, batch_size) < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch sizes and learning-rate must be positive")
    config, vocab, reference = _assets(root, "pretrained_backbone")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_network(vocab, **config["architecture"])
    loaded = load_pretrained(model, torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True))
    model.to(device)
    tokens, statistics = encode_reactions(train_data.reactions, vocab, reference)
    labels = np.asarray(train_data.labels, dtype=np.float32) / 100.
    if not np.isfinite(labels).all() or np.any((labels < 0) | (labels > 1)):
        raise ValueError("HiCLR training yields must be finite percentages in [0,100]")
    rows = [(src, tgt, float(label)) for (src, tgt), label in zip(tokens, labels)]
    loader = DataLoader(rows, batch_size=train_batch_size, shuffle=True, drop_last=False, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam([{"params": model.decoder.parameters(), "lr": learning_rate},
                                  {"params": model.encoder.parameters(), "lr": learning_rate * .1}], weight_decay=0.)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for src, tgt, target in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(src.to(device), tgt.to(device))
            loss = torch.nn.functional.mse_loss(prediction, target.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite HiCLR training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(target)
        history.append(total / len(rows))
        print(f"[train] {output.name} epoch={epoch + 1}/{epochs} loss={history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "pytorch_model.bin")
    for name in ("vocab.json", "bh_input_reference.json"):
        shutil.copyfile(root / name, output / name)
    write_json(output / "config.json", {**config, "role": "yield_finetuned"})
    training = {"initial_checkpoint": str(root.resolve()), "initial_checkpoint_sha256": sha256(root / "pytorch_model.bin"),
        "initialization": "official_hierarchical_contrastive_and_retrosynthesis_pretrained_backbone", "pretrained_loading": loaded,
        "variant": VARIANT, "paper_condition_adapter": False, "all_backbone_parameters_trainable": True,
        "epochs": epochs, "seed": seed, "train_batch_size": train_batch_size, "learning_rate": learning_rate,
        "encoder_learning_rate": learning_rate * .1, "optimizer": "torch.optim.Adam", "weight_decay": 0., "adam_epsilon": 1e-8,
        "scheduler": None, "gradient_clipping": None, "loss": "MSE_on_fraction_yields", "drop_last": False,
        "selection": "final_fixed_epoch", "n_train": len(rows), "epoch_train_loss": history, "input_statistics": statistics,
        "recipe": "upstream_defaults_and_full_finetuning_example; dropout_0_from_arg_default; merged_condition_SMILES; no_test_tuning"}
    write_json(output / "benchmark.json", {"version": 1, "model": "hiclr", "variant": VARIANT, "yield_units": "percent",
        "split_identity": split_identity, "label_transform": {"type": "fraction", "scale": 100.}, "training": training})
    del model, optimizer, loader, prediction, loss
    return create_predictor(output, None, device=device, batch_size=batch_size)


def _bh_input_reference(reactions, official):
    """Align released author inputs by molecular identity, never by row order."""
    import numpy as np
    from rdkit import Chem
    from models.hiclr.source.smiles import canonical_smiles

    solvent = canonical_smiles("CS(=O)C")
    def molecular_identity(smiles):
        # The released HiCLR BH table omits ligand stereochemistry present in
        # rxn_yields. Match identities without stereo, retain the author's exact
        # stereochemistry in model inputs, and verify all aligned labels below.
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    def key(precursors, product):
        return (tuple(sorted(molecular_identity(x) for x in precursors)), molecular_identity(product))
    released = {}
    for text, label in zip(official["reactants>reagents>production"], official["class"]):
        reactants, conditions, product = text.split(">")
        parts = reactants.split(".") + conditions.split(".")
        if sum(canonical_smiles(x) == solvent for x in parts) != 1:
            raise ValueError("Expected the author's fixed BH DMSO solvent")
        parts = [x for x in parts if canonical_smiles(x) != solvent]
        identity = key(parts, product)
        if identity in released:
            raise ValueError("Duplicate released HiCLR BH reaction identity")
        released[identity] = (float(label), text, parts, product)
    reference = {"version": 1, "variant": VARIANT, "component_smiles": {}, "product_smiles": {}, "solvent": solvent,
                 "omit_common_component": "fixed_Pd_precatalyst", "canonical_order": "length_then_lexicographic"}
    aligned_labels, aligned_inputs, seen = [], [], set()
    for reaction in reactions:
        parts = reaction_components(reaction)
        selected = [parts[i] for i in (0, 1, 3, 4, 5)]
        identity = key(selected, parts[6])
        label, text, official_parts, official_product = released[identity]
        seen.add(identity)
        lookup = {molecular_identity(component): canonical_smiles(component) for component in official_parts}
        for component in selected:
            value = lookup[molecular_identity(component)]
            if component in reference["component_smiles"] and reference["component_smiles"][component] != value:
                raise ValueError("Inconsistent author BH molecule serialization")
            reference["component_smiles"][component] = value
        reference["product_smiles"][parts[6]] = canonical_smiles(official_product)
        aligned_labels.append(label)
        aligned_inputs.append(text)
    if len(seen) != len(released) or len(seen) != len(reactions):
        raise ValueError("HiCLR BH data do not map one-to-one onto the common BH workbook")
    return reference, np.asarray(aligned_labels), aligned_inputs


def prepare_assets(root, *, workers=4, repeats=5, seed=42, archive_dir=None):
    import numpy as np
    import pandas as pd
    import torch

    root = local_path(root)
    source_dir, data_dir, pretrained = root / "source", root / "data/Buchwald-Hartwig", root / "pretrained/hiclr"
    source_dir.mkdir(parents=True, exist_ok=True)
    previous_path = root / "provenance.json"
    previous = read_json(previous_path).get("files", {}) if previous_path.is_file() else {}
    upstream = f"https://raw.githubusercontent.com/wujialu/HiCLR/{REVISION}/"
    yields = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    workbook = data_dir / "Dreher_and_Doyle_input_data.xlsx"
    jobs = [(upstream + remote, source_dir / target) for remote, target in REFERENCE_FILES.items()]
    jobs += [(upstream + "models/" + name, source_dir / "upstream_models" / name) for name in TRANSFORMER_FILES]
    jobs += [(yields + "data/Buchwald-Hartwig/" + workbook.name, workbook),
             (yields + "rxn_yields/data.py", source_dir / "rxn_yields_data.py"),
             (yields + "LICENSE", source_dir / "rxn_yields_LICENSE")]
    def fetch(job):
        url, path = job
        relative = path.relative_to(root).as_posix()
        record = download_file(url, path, previous.get(relative))
        print(f"[asset] {relative}", flush=True)
        return relative, record
    with ThreadPoolExecutor(max_workers=workers) as executor:
        files = dict(executor.map(fetch, jobs))
    for name in TRANSFORMER_FILES:
        text = (source_dir / "upstream_models" / name).read_text()
        text = text.replace("from models.", "from models.hiclr.source.transformer.")
        if name == "decoder.py":
            text = text.replace("MAX_SIZE = 5000", "MAX_SIZE = 512")
        target = source_dir / "transformer" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    tree = ast.parse((source_dir / "upstream_smiles_utils.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {"canonical_smiles", "smi_tokenizer"}]
    (source_dir / "smiles.py").write_text('# Extracted unchanged from the pinned official smiles_utils.py.\n'
        'import re\nfrom rdkit import Chem\n\n' + ast.unparse(ast.Module(body=nodes, type_ignores=[])) + '\n')
    archives = {}
    for name, md5 in ARCHIVES.items():
        path = root / "pretrained" / name
        url = f"https://zenodo.org/records/11169946/files/{name}?download=1"
        if archive_dir is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(archive_dir) / name, path)
        if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest() != md5:
            download_file(url, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f"Official Zenodo MD5 mismatch: {path}")
        archives[name] = path
        files[path.relative_to(root).as_posix()] = {"url": url, "md5": md5, "sha256": sha256(path), "bytes": path.stat().st_size}
    with zipfile.ZipFile(archives["data.zip"]) as archive:
        src, tgt = pickle.loads(archive.read("data/vocab_share.pk"))
        vocab = {"src": src, "tgt": tgt}
        official_bytes = archive.read("data/yield/buchward/dy/processed.csv")
    official = pd.read_csv(io.BytesIO(official_bytes))
    (data_dir / "official_processed.csv").write_bytes(official_bytes)
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    frozen = source_dir / "bh_smiles_reference.json"
    common = read_json(ROOT / "models/yieldbert/source/bh_smiles_reference.json")
    if sha256(workbook) != common["source_workbook_sha256"] or sha256(source_dir / "rxn_yields_data.py") != common["builder_sha256"]:
        raise ValueError("BH workbook/builder differ from the common frozen reference")
    shutil.copyfile(ROOT / "models/yieldbert/source/bh_smiles_reference.json", frozen)
    reactions = build_official_reactions(frame, common)
    reference, labels, aligned = _bh_input_reference(reactions, official)
    if len(frame) != 3955 or not np.allclose(labels, frame["Output"], rtol=0, atol=1e-4):
        raise ValueError("Released HiCLR BH labels differ from the common workbook")
    pretrained.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives["checkpoint.zip"]) as archive:
        original = root / "pretrained/model_pretrain_best_mAP.pt"
        with archive.open("checkpoint/supcon_hierar/model_pretrain_best_mAP.pt") as handle, original.open("wb") as target:
            shutil.copyfileobj(handle, target)
    raw = torch.load(original, map_location="cpu", weights_only=False)
    state = {key: value for key, value in raw["model"].items() if ".position." not in key and not key.endswith(".mask")}
    model = build_network(vocab, **ARCHITECTURE)
    loading = load_pretrained(model, state)
    torch.save(state, pretrained / "pytorch_model.bin")
    write_json(pretrained / "vocab.json", vocab)
    write_json(pretrained / "bh_input_reference.json", reference)
    write_json(pretrained / "config.json", {"version": 1, "model": "hiclr", "variant": VARIANT, "paper_condition_adapter": False,
        "role": "pretrained_backbone", "revision": REVISION, "architecture": ARCHITECTURE,
        **{name + "_sha256": sha256(pretrained / name) for name in ("vocab.json", "bh_input_reference.json")}})
    tokens, statistics = encode_reactions(reactions, vocab, reference)
    # Independent direct application of the author's tokenizer/canonicalizer to
    # each released reaction, including all its conditions, after identity alignment.
    from models.hiclr.source.smiles import canonical_smiles, smi_tokenizer
    stoi = {token: i for i, token in enumerate(src)}
    for actual, text in zip(tokens, aligned):
        r, c, p = text.split(">")
        expected_src = [stoi["<UNK>"]] + [stoi.get(t, 0) for t in smi_tokenizer(canonical_smiles(p))]
        expected_tgt = [stoi["<sos>"]] + [stoi.get(t, 0) for t in smi_tokenizer(canonical_smiles(r + "." + c))] + [stoi["<eos>"]]
        if actual != (expected_src, expected_tgt):
            raise ValueError("BH input token IDs differ from direct canonicalized released reaction inputs")
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01", "sha256": sha256(workbook),
              "yield_units": "percent", "reaction_reference": "../../source/bh_smiles_reference.json", "reaction_reference_sha256": sha256(frozen)}
    paths = generate_random_splits(data_dir, source, len(frame), repeats=repeats, seed=seed, dataset="buchwald_hartwig_ahneman")
    generated = [frozen, source_dir / "smiles.py", *[source_dir / "transformer" / name for name in TRANSFORMER_FILES],
                 pretrained / "config.json", pretrained / "vocab.json", pretrained / "bh_input_reference.json", pretrained / "pytorch_model.bin"]
    write_json(previous_path, {"version": 1, "repositories": {"hiclr": {"url": "https://github.com/wujialu/HiCLR", "revision": REVISION},
        "rxn_yields": {"url": "https://github.com/rxn4chemistry/rxn_yields", "revision": YIELDS_REVISION}}, "files": files,
        "variant": VARIANT, "paper_condition_adapter": False, "pretraining_step": int(raw["step"]), "pretrained_loading": loading,
        "generated": {p.relative_to(root).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in generated},
        "alignment": {"n_rows": len(frame), "all_reaction_identities_match": True, "max_label_difference": float(np.max(abs(labels-frame["Output"]))),
            "all_merged_condition_token_ids_match": True, "max_src_length": max(len(x[0]) for x in tokens),
            "max_tgt_length": max(len(x[1]) for x in tokens), "input_statistics": statistics},
        "adaptations": ["User-approved full fine-tuning with conditions merged into SMILES; not the paper condition-adapter variant",
            "Official model computations unchanged; namespace imports adapted", "Deterministic position/mask buffers regenerated at downstream size 512",
            "Unused prompt embedding absent from released checkpoint is not used in this variant",
            "Author BH inputs include fixed DMSO, omit fixed Pd precatalyst and omit ligand stereo; identity-match without stereo, retain author input SMILES",
            "Final fixed epoch; no test-label access during training or model selection"]})
    print(f"Prepared HiCLR ({VARIANT}): {len(paths)} ratio JSONs / {len(paths) * repeats} runs", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--model-root", default=str(ROOT / "models/hiclr"))
    parser.add_argument("--archive-dir", help="Reuse previously downloaded official checkpoint.zip and data.zip (verified by MD5)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("workers/repeats must be positive and split seeds must fit in uint32")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    prepare_assets(args.model_root, workers=args.workers, repeats=args.repeats, seed=args.seed, archive_dir=args.archive_dir)


if __name__ == "__main__":
    main()
