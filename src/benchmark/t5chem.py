"""T5Chem preparation, PubChem-pretrained fine-tuning and BH yield prediction.

The published regression head and collator are used from pinned MIT-licensed
source snapshots. The upstream text-vocabulary tokenizer avoids torchtext.
Model imports are deferred until CUDA visibility has been configured by the task.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shutil
import sys
import tarfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_json, sha256, write_json,
)
from src.util.artifacts import ROOT, local_path

PAPER_REVISION = "3975d1a79a38cb83ad56d1c13be53a1b4b8de682"
TOKENIZER_REVISION = "06efc59edeace3005da435d1a118965c6b9c84e0"
YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
ARCHIVE_BASE = "https://zenodo.org/records/14280768/files/"
ARCHIVES = {"simple_pretrain.tar.bz2": "0c792d4cb198e433291d9b8a22c3ab21",
            "C_N_yield.tar.bz2": "41abdeb4e6438146f8dbeed77229b631"}


def build_input_reference(reactions, official_inputs):
    """Recover the author's BH serialization as small, label-free component maps.

    Official T5Chem combines ligand and precatalyst, includes DMSO, separates
    reactants/reagents, and uses dative bonds. No new RDKit canonicalization is
    performed, so this input remains stable across RDKit installations.
    """
    maps = {key: {} for key in ("aryl", "amine", "ligand_complex", "base", "additive", "product")}
    catalysts, solvents = set(), set()
    if len(reactions) != len(official_inputs):
        raise ValueError("T5Chem and common BH source row counts differ")
    for raw, official in zip(reactions, official_inputs):
        left, product = raw.split(">>")
        components = left.split(".")
        parts = re.split(r"(?<!-)>", official)  # Do not split the dative '->' bond.
        if len(components) != 6 or len(parts) != 3:
            raise ValueError("Unexpected BH reaction component layout")
        reactants, agents = parts[0].split("."), parts[1].split(".")
        if len(reactants) != 2 or len(agents) != 4:
            raise ValueError("Unexpected upstream T5Chem BH reactant/reagent layout")
        catalysts.add(components[2])
        solvents.add(agents[3])
        pairs = [("aryl", components[0], reactants[0]), ("amine", components[1], reactants[1]),
                 ("ligand_complex", components[3], agents[0]), ("base", components[4], agents[2]),
                 ("additive", components[5], agents[1]), ("product", product, parts[2])]
        for category, key, value in pairs:
            previous = maps[category].setdefault(key, value)
            if previous != value:
                raise ValueError(f"T5Chem BH row alignment is inconsistent for {category}: {key}")
    if len(catalysts) != 1 or len(solvents) != 1:
        raise ValueError("BH must have one fixed precatalyst and solvent")
    reference = {"version": 1, "maps": maps, "catalyst": next(iter(catalysts)),
                 "solvent": next(iter(solvents)), "contains_labels": False}
    if [format_bh_input(text, reference) for text in reactions] != list(official_inputs):
        raise ValueError("Failed to reproduce every official T5Chem BH input")
    return reference


def format_bh_input(reaction, reference):
    try:
        left, product = reaction.split(">>")
        aryl, amine, catalyst, ligand, base, additive = left.split(".")
        if catalyst != reference["catalyst"]:
            raise ValueError("Unknown BH precatalyst")
        maps = reference["maps"]
        reactants = maps["aryl"][aryl] + "." + maps["amine"][amine]
        agents = ".".join([maps["ligand_complex"][ligand], maps["additive"][additive],
                           maps["base"][base], reference["solvent"]])
        return reactants + ">" + agents + ">" + maps["product"][product]
    except (KeyError, ValueError) as error:
        raise ValueError("T5Chem's frozen BH input reference cannot represent this reaction: "
                         + reaction) from error


def _components():
    from models.t5chem.source.data_utils import data_collator
    from models.t5chem.source.model import T5ForProperty
    from models.t5chem.source.mol_tokenizers import SimpleTokenizer

    class CharacterTokenizer(SimpleTokenizer):
        def _convert_token_to_id(self, token):
            # HF 4.25 probes new special tokens before adding them. Restore
            # the legacy torchtext vocabulary's unknown-token fallback; the
            # author's newer text vocabulary uses a plain dict instead.
            return self.vocab.stoi.get(token, self.vocab.stoi[self.unk_token])

    return T5ForProperty, CharacterTokenizer, data_collator


def _assets(checkpoint):
    root = Path(checkpoint)
    settings = read_json(root / "adapter_config.json")
    if settings.get("model") != "t5chem" or settings.get("version") != 1:
        raise ValueError(f"Not T5Chem benchmark assets: {root}")
    path = root / settings["input_reference"]
    if sha256(path) != settings["input_reference_sha256"]:
        raise ValueError(f"T5Chem input reference checksum mismatch: {path}")
    return settings, read_json(path), path


def _load_model(checkpoint, *, initialize_head):
    from transformers import T5Config

    Model, Tokenizer, _ = _components()
    root = Path(checkpoint)
    config = T5Config.from_pretrained(root, local_files_only=True)
    if initialize_head:
        if getattr(config, "head_type", None) or getattr(config, "task_type", None) != "pretrain":
            raise ValueError("T5Chem train-eval requires PubChem-pretrained weights, not a yield-finetuned model")
    elif getattr(config, "head_type", None) != "regression":
        raise ValueError("T5Chem evaluation requires a trained regression head")
    tokenizer = Tokenizer(vocab_file=str(root / "vocab.txt"))
    if len(tokenizer) != config.vocab_size or config.pad_token_id != tokenizer.pad_token_id:
        raise ValueError("T5Chem's vocabulary/token IDs do not match its pretrained embeddings")
    # The paper's head is Sequential(Linear(bias=True), LogSoftmax). Full normal
    # construction preserves that initialization with newer transformers versions.
    model, loading = Model.from_pretrained(
        root, config=config, head_type="regression", local_files_only=True,
        output_loading_info=True, _fast_init=False,
    )
    permitted = ("lm_head.",) if initialize_head else ()
    missing = [key for key in loading["missing_keys"] if not key.startswith(permitted)]
    if missing or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"Incomplete T5Chem checkpoint: {loading}")
    model.config.task_type = "regression"
    model.config.tokenizer = "simple"
    return model, tokenizer


def _encode(tokenizer, reactions, reference, max_length):
    texts = ["Yield:" + format_bh_input(reaction, reference) for reaction in reactions]
    encoded = tokenizer(texts, max_length=max_length, truncation=True, padding=False,
                         return_attention_mask=True, return_token_type_ids=False)
    # The prompt is one protected special token, and every other character is
    # one token. Upstream adds neither BOS nor EOS to these inputs.
    truncated = sum(len(text) - len("Yield:") + 1 > max_length for text in texts)
    return [{"input_ids": ids, "attention_mask": mask}
            for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])], truncated


def create_predictor(checkpoint, train_data, *, device, batch_size=64):
    return T5ChemPredictor(checkpoint, device=device, batch_size=batch_size)


class T5ChemPredictor:
    def __init__(self, checkpoint, *, device, batch_size=64):
        self.device, self.batch_size = device, batch_size
        root = Path(checkpoint)
        self.settings, self.reference, _ = _assets(root)
        saved = read_json(root / "benchmark.json")
        if saved.get("model") != "t5chem" or saved.get("label_transform", {}).get("type") != "soft_label_percent":
            raise ValueError("Not a calibrated T5Chem yield checkpoint")
        self.model, self.tokenizer = _load_model(root, initialize_head=False)
        self.model.to(device).eval()
        self.checkpoint_sha256 = sha256(root / "pytorch_model.bin")
        self.metadata = {"implementation": "upstream_T5ForProperty_paper_regression_head",
                         "model_revision": PAPER_REVISION, "tokenizer_revision": TOKENIZER_REVISION,
                         "input_format": "official_BH_reactants>reagents>product", "prefix": "Yield:",
                         "input_reference_sha256": self.settings["input_reference_sha256"],
                         "max_source_length": self.settings["max_source_length"], "n_truncated_inputs": 0,
                         "label_transform": saved["label_transform"], "training": saved["training"],
                         "split_identity": saved.get("split_identity")}

    def predict(self, reactions):
        import numpy as np
        import torch

        examples, count = _encode(self.tokenizer, reactions, self.reference, self.settings["max_source_length"])
        self.metadata["n_truncated_inputs"] += count
        result = []
        with torch.inference_mode():
            for start in range(0, len(examples), self.batch_size):
                batch = self.tokenizer.pad(examples[start:start + self.batch_size], padding=True, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in batch.items()}
                log_probabilities = self.model(**inputs, use_cache=False).logits
                # The original head returns two log probabilities when labels
                # are absent. Convert them without providing any test labels.
                result.append((log_probabilities[:, 1].exp() * 100).cpu().numpy().astype(np.float64))
        return np.concatenate(result)


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=100, train_batch_size=32, learning_rate=None, seed=42,
                    split_identity=None):
    from functools import partial
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    from transformers.optimization import AdamW

    root, output = Path(checkpoint), Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Training output exists: {output}; use a new --checkpoint-dir or --mode evaluate")
    if train_data is None or len(train_data.labels) < 2 or min(epochs, train_batch_size, batch_size) < 1:
        raise ValueError("Need at least two training rows and positive epochs/batch sizes")
    learning_rate = 5e-4 if learning_rate is None else learning_rate
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")
    settings, reference, reference_path = _assets(root)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    model, tokenizer = _load_model(root, initialize_head=True)
    examples, truncated = _encode(tokenizer, train_data.reactions, reference, settings["max_source_length"])
    targets = np.clip(train_data.labels, 0, 100)
    dataset = [{"input_ids": torch.tensor(example["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(example["attention_mask"], dtype=torch.long),
                "decoder_input_ids": torch.tensor([target], dtype=torch.float32)}
               for example, target in zip(examples, targets)]
    _, _, collator = _components()
    loader = DataLoader(dataset, batch_size=train_batch_size, shuffle=True, drop_last=False,
                        generator=torch.Generator().manual_seed(seed),
                        collate_fn=partial(collator, pad_token_id=tokenizer.pad_token_id))
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, eps=1e-8, weight_decay=0,
                      correct_bias=True, no_deprecation_warning=True)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                               num_training_steps=len(loader) * epochs)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite T5Chem loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(batch["labels"])
        history.append(total / len(dataset))
        print(f"[train] {output.name} epoch={epoch + 1}/{epochs} "
              f"lr={optimizer.param_groups[0]['lr']:.6g} loss={history[-1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=False)
    tokenizer.save_vocabulary(str(output))
    shutil.copyfile(reference_path, output / "bh_input_reference.json")
    write_json(output / "adapter_config.json", {**settings, "input_reference": "bh_input_reference.json"})
    training = {"initialization": "official_PubChem_pretrained_T5", "initial_checkpoint": str(root.resolve()),
                "initial_checkpoint_sha256": sha256(root / "pytorch_model.bin"),
                "model_revision": PAPER_REVISION, "tokenizer_revision": TOKENIZER_REVISION,
                "epochs": epochs, "seed": seed, "train_batch_size": train_batch_size,
                "n_train": len(dataset), "learning_rate": learning_rate,
                "optimizer": "transformers.optimization.AdamW", "weight_decay": 0, "adam_epsilon": 1e-8,
                "correct_bias": True, "scheduler": "linear", "warmup_steps": 0, "max_grad_norm": 1.0,
                "drop_last": False, "epoch_train_loss": history, "selection": "final_fixed_epoch",
                "n_clipped_training_labels": int(np.count_nonzero(targets != train_data.labels)),
                "n_truncated_training_inputs": truncated}
    write_json(output / "benchmark.json", {"version": 1, "model": "t5chem", "yield_units": "percent",
        "split_identity": split_identity, "training": training,
        "label_transform": {"type": "soft_label_percent", "target": "[1-y/100, y/100]",
                            "training_clip": [0, 100], "prediction": "100*exp(log_probability_of_max)"}})
    del model, optimizer, scheduler, loader, batch, inputs, loss
    return create_predictor(output, None, device=device, batch_size=batch_size)


def _extract_member(archive, member, destination):
    """Extract only named regular files; never unpack archive directories/code."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    info = archive.getmember(member)
    if not info.isfile():
        raise ValueError(f"Expected an ordinary file in T5Chem archive: {member}")
    with archive.extractfile(info) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target)


def prepare_assets(root, *, workers=4, repeats=5, seed=42):
    import numpy as np
    import pandas as pd

    root = local_path(root)
    data_dir = root / "data/Buchwald-Hartwig"
    pretrained = root / "pretrained/simple"
    paper = f"https://raw.githubusercontent.com/HelloJocelynLu/t5chem/{PAPER_REVISION}/"
    modern = f"https://raw.githubusercontent.com/HelloJocelynLu/t5chem/{TOKENIZER_REVISION}/"
    yields = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    jobs = [(paper + "t5chem/" + name, root / "source" / name)
            for name in ["model.py", "data_utils.py", "run_trainer.py", "trainer.py", "run_prediction.py"]]
    jobs += [(paper + "t5chem/mol_tokenizers.py", root / "source/mol_tokenizers_legacy.py"),
             (modern + "t5chem/mol_tokenizers.py", root / "source/mol_tokenizers.py")]
    jobs += [(paper + name, root / "source" / name) for name in ["README.rst", "LICENSE", "C_N_yield.sbatch"]]
    jobs += [(ARCHIVE_BASE + name + "?download=1",
              (root / "pretrained" if name.startswith("simple") else data_dir) / name) for name in ARCHIVES]
    jobs += [(yields + "data/Buchwald-Hartwig/Dreher_and_Doyle_input_data.xlsx",
              data_dir / "Dreher_and_Doyle_input_data.xlsx"),
             (yields + "rxn_yields/data.py", root / "source/rxn_yields_data.py")]
    provenance_path = root / "provenance.json"
    previous = read_json(provenance_path).get("files", {}) if provenance_path.exists() else {}
    def fetch(job):
        url, path = job
        relative = path.relative_to(root).as_posix()
        result = download_file(url, path, previous.get(relative))
        if path.name in ARCHIVES:
            digest = hashlib.md5()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != ARCHIVES[path.name]:
                raise ValueError(f"T5Chem archive does not match the author's published checksum: {path}")
            result["published_md5"] = ARCHIVES[path.name]
        print(f"[asset] {relative}", flush=True)
        return relative, result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = dict(pool.map(fetch, jobs))
    with tarfile.open(root / "pretrained/simple_pretrain.tar.bz2") as archive:
        for name in ("config.json", "pytorch_model.bin", "vocab.txt"):
            _extract_member(archive, "models/pretrain/simple/" + name, pretrained / name)
    official_table = data_dir / "official_reactions.txt"
    with tarfile.open(data_dir / "C_N_yield.tar.bz2") as archive:
        _extract_member(archive, "data/C_N_yield/MFF_FullCV_01.txt", official_table)
    reference_path = ROOT / "models/yieldbert/source/bh_smiles_reference.json"
    chemistry = read_json(reference_path)
    workbook = data_dir / "Dreher_and_Doyle_input_data.xlsx"
    if (chemistry["source_workbook_sha256"] != sha256(workbook)
            or chemistry["builder_sha256"] != sha256(root / "source/rxn_yields_data.py")):
        raise ValueError("Frozen BH chemistry reference does not match source workbook/builder")
    frozen = root / "source/bh_smiles_reference.json"
    shutil.copyfile(reference_path, frozen)
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    common_inputs = build_official_reactions(frame, chemistry)
    rows = [line.rsplit(" ", 1) for line in official_table.read_text().splitlines()]
    official_inputs = [row[0] for row in rows]
    if len(frame) != 3955 or len(rows) != len(frame) or not np.allclose(
            np.asarray([float(row[1]) for row in rows]), frame["Output"], rtol=0, atol=1e-8):
        raise ValueError("Official T5Chem BH rows/yields do not match the complete fixed source order")
    input_reference = root / "source/bh_input_reference.json"
    write_json(input_reference, build_input_reference(common_inputs, official_inputs))
    base_vocab = (pretrained / "vocab.txt").read_text().splitlines()
    if set("".join(official_inputs)) - set(base_vocab):
        raise ValueError("Official BH strings contain characters absent from pretrained vocabulary")
    write_json(pretrained / "adapter_config.json", {"version": 1, "model": "t5chem",
        "model_revision": PAPER_REVISION, "tokenizer_revision": TOKENIZER_REVISION,
        "input_reference": "../../source/bh_input_reference.json",
        "input_reference_sha256": sha256(input_reference), "max_source_length": 500})
    source = {"path": workbook.name, "format": "buchwald_hartwig", "sheet_name": "FullCV_01",
              "sha256": sha256(workbook), "yield_units": "percent",
              "reaction_reference": "../../source/bh_smiles_reference.json",
              "reaction_reference_sha256": sha256(frozen)}
    paths = generate_random_splits(data_dir, source, len(frame), repeats=repeats, seed=seed,
                                   dataset="buchwald_hartwig_ahneman")
    generated = [pretrained / name for name in ("config.json", "pytorch_model.bin", "vocab.txt")]
    generated += [official_table, frozen, input_reference]
    write_json(provenance_path, {"version": 1, "repositories": {
        "t5chem_paper": {"url": "https://github.com/HelloJocelynLu/t5chem", "revision": PAPER_REVISION},
        "t5chem_text_tokenizer": {"url": "https://github.com/HelloJocelynLu/t5chem", "revision": TOKENIZER_REVISION},
        "rxn_yields": {"url": "https://github.com/rxn4chemistry/rxn_yields", "revision": YIELDS_REVISION}},
        "model_archive_record": "https://zenodo.org/records/14280768", "files": files,
        "extracted_or_generated": {p.relative_to(root).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
                                   for p in generated},
        "alignment": {"n_rows": 3955, "official_inputs_reproduced": True,
                      "labels_match_complete_source_order": True,
                      "max_input_tokens_including_prompt": max(map(len, official_inputs)) + 1},
        "adaptations": ["Author's text-vocabulary tokenizer avoids legacy torchtext",
                        "Restore legacy unknown-token fallback when HF registers task tokens",
                        "Paper-era biased linear regression head and KL loss retained unchanged",
                        "No-label inference converts two log probabilities into percentage yield",
                        "Shared index splits; fixed final epoch; model seed defaults to shared seed 42"]})
    print(f"Prepared T5Chem: {len(paths)} ratio JSONs / {len(paths) * repeats} runs, "
          "official PubChem-pretrained weights and exact BH input reference", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--model-root", default=str(ROOT / "models/t5chem"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1 or not 0 <= args.seed < 2**32 - args.repeats:
        parser.error("workers/repeats must be positive and split seeds must fit in uint32")
    prepare_assets(args.model_root, workers=args.workers, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
