"""YieldBERT preparation, independent split training and yield prediction.

Prepare assets with ``python -m src.benchmark.yieldbert prepare``; task modules
construct the predictor through ``create_predictor``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark.util import (
    build_official_reactions, download_file, generate_random_splits, read_index_splits,
    read_json, sha256, write_json,
)
from src.util.artifacts import ROOT, local_path


YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
RXNFP_REVISION = "6fd48f4927c2178555cc5d71dbfb225fb178f43c"
DATA_FILE = "data/Buchwald-Hartwig/Dreher_and_Doyle_input_data.xlsx"
LEGACY_TRAINING_URL = (
    "https://raw.githubusercontent.com/ThilinaRajapakse/simpletransformers/v0.34.4/"
    "simpletransformers/classification/classification_model.py"
)


def create_predictor(checkpoint, train_data, *, device, batch_size=32):
    """Common model factory; return percentage-point yields without clipping."""
    return YieldBERTPredictor(checkpoint, train_data, device=device, batch_size=batch_size)


class YieldBERTPredictor:
    """Return untruncated percentage-point predictions to the common scorer.

    RXNFP's SmilesClassificationModel uses the same Hugging Face BERT class and
    SMILES tokenizer. Loading those directly avoids its optional legacy training
    dependencies; no learned parameter is replaced or retrained.
    """

    def __init__(self, checkpoint, train_data, *, device, batch_size=32):
        import torch
        from transformers import BertForSequenceClassification
        from rxnfp.tokenization import SmilesTokenizer

        self.torch = torch
        self.checkpoint = Path(checkpoint)
        self.batch_size = batch_size
        self.device = device
        metadata_path = self.checkpoint / "benchmark.json"
        metadata = read_json(metadata_path) if metadata_path.is_file() else {}
        if metadata and metadata.get("model") != "yieldbert":
            raise ValueError(f"Checkpoint metadata is not for YieldBERT: {metadata_path}")
        normalization = metadata.get("label_transform")
        if normalization:
            if normalization.get("type") != "standardize":
                raise ValueError("YieldBERT requires a standardize label transform")
            self.mean = float(normalization["mean"])
            self.std = float(normalization["std"])
            normalization_source = str(metadata_path)
        elif train_data is not None:
            self.mean = float(train_data.labels.mean())
            self.std = float(train_data.labels.std(ddof=1))
            normalization_source = str(train_data.path)
        else:
            raise ValueError("YieldBERT needs checkpoint benchmark.json or its original training rows "
                             "to recover label mean/std; never estimate them from test labels")
        if not np.isfinite([self.mean, self.std]).all() or self.std <= 0:
            raise ValueError("Invalid YieldBERT training-label mean/std")
        arguments = self.checkpoint / "model_args.json"
        args = read_json(arguments) if arguments.is_file() else {}
        self.max_length = int(metadata.get("max_length", args.get("max_seq_length", 300)))
        vocab = self.checkpoint / "vocab.txt"
        if not vocab.is_file():
            raise FileNotFoundError(f"Missing SMILES vocabulary {vocab}; prepare the official assets first")
        self.tokenizer = SmilesTokenizer(str(vocab), do_lower_case=False)
        self.model, loading = BertForSequenceClassification.from_pretrained(
            str(self.checkpoint), local_files_only=True, output_loading_info=True,
        )
        missing = [name for name in loading["missing_keys"] if not name.endswith("position_ids")]
        if missing or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise ValueError(f"Incomplete YieldBERT checkpoint: {loading}")
        if self.model.config.num_labels != 1 or self.model.config.vocab_size != len(self.tokenizer):
            raise ValueError("YieldBERT requires a scalar regressor and matching SMILES vocabulary")
        self.model.to(device).eval()
        self.checkpoint_sha256 = sha256(self.checkpoint / "pytorch_model.bin")
        self.metadata = {"implementation": "transformers.BertForSequenceClassification",
                         "tokenizer": "rxnfp.tokenization.SmilesTokenizer", "max_length": self.max_length,
                         "normalization_source": normalization_source, "label_mean": self.mean,
                         "label_std": self.std, "label_std_ddof": 1, "n_truncated_inputs": 0,
                         "split_identity": metadata.get("split_identity"),
                         "training": metadata.get("training")}

    def predict(self, reactions):
        result = []
        with self.torch.inference_mode():
            for offset in range(0, len(reactions), self.batch_size):
                texts = reactions[offset:offset + self.batch_size]
                for text in texts:
                    tokens = self.tokenizer.tokenize(text)
                    if "".join(tokens) != text:
                        raise ValueError(f"SMILES tokenizer would silently discard characters: {text!r}")
                    self.metadata["n_truncated_inputs"] += int(len(tokens) + 2 > self.max_length)
                inputs = self.tokenizer(texts, padding="max_length", truncation=True,
                                        max_length=self.max_length, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                logits = self.model(**inputs).logits.reshape(-1)
                result.append(logits.cpu().numpy().astype(np.float64))
        return np.concatenate(result) * self.std + self.mean


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir,
                    epochs=10, train_batch_size=16, learning_rate=None, seed=42,
                    split_identity=None):
    """Fit a fresh regressor from MLM-pretrained BERT, using training labels only.

    Reproduce the upstream SimpleTransformers 0.34.4 mode transition: its first
    epoch runs in train mode, then epoch-end evaluation leaves the model in eval
    mode for every subsequent optimization epoch. Gradients remain enabled.
    This preserves its effective dropout schedule without evaluating test labels.
    """
    import random
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import BertConfig, BertForSequenceClassification, get_linear_schedule_with_warmup
    from rxnfp.tokenization import SmilesTokenizer

    checkpoint, output_dir = Path(checkpoint), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Training output exists: {output_dir}; use a new --checkpoint-dir or --mode evaluate")
    if train_data is None or len(train_data.labels) < 2:
        raise ValueError("YieldBERT training requires at least two training rows")
    if epochs < 1 or train_batch_size < 1:
        raise ValueError("epochs and train-batch-size must be positive")
    learning_rate = 9.659e-5 if learning_rate is None else learning_rate
    if learning_rate <= 0:
        raise ValueError("learning-rate must be positive")
    config = BertConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if config.architectures and any("SequenceClassification" in name for name in config.architectures):
        raise ValueError("--mode train-eval requires MLM-pretrained BERT, not BH yield-finetuned weights")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mean, std = float(train_data.labels.mean()), float(train_data.labels.std(ddof=1))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Training-label sample std must be finite and positive")
    config.num_labels = 1
    config.problem_type = "regression"
    config.hidden_dropout_prob = 0.7987
    model, loading = BertForSequenceClassification.from_pretrained(
        str(checkpoint), config=config, local_files_only=True, output_loading_info=True,
    )
    missing = [name for name in loading["missing_keys"]
               if not name.startswith(("classifier.", "bert.pooler.")) and not name.endswith("position_ids")]
    if missing or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"Incomplete pretrained BERT encoder: {loading}")
    tokenizer = SmilesTokenizer(str(checkpoint / "vocab.txt"), do_lower_case=False)
    if len(tokenizer) != config.vocab_size:
        raise ValueError("Pretrained BERT and SMILES vocabulary sizes differ")
    arguments = checkpoint / "model_args.json"
    max_length = int(read_json(arguments).get("max_seq_length", 300)) if arguments.is_file() else 300
    if max_length > config.max_position_embeddings:
        raise ValueError("max_seq_length exceeds BERT's position embeddings")
    for text in train_data.reactions:
        if "".join(tokenizer.tokenize(text)) != text:
            raise ValueError(f"SMILES tokenizer would silently discard characters: {text!r}")
    encoded = tokenizer(train_data.reactions, padding="max_length", truncation=True,
                        max_length=max_length, return_tensors="pt")
    keys = tuple(encoded)
    targets = torch.tensor((train_data.labels - mean) / std, dtype=torch.float32)
    dataset = TensorDataset(*(encoded[key] for key in keys), targets)
    loader = DataLoader(dataset, batch_size=train_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, eps=1e-8, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                               num_training_steps=len(loader) * epochs)
    history = []
    modes = []
    for epoch in range(epochs):
        # Upstream v0.34.4 calls train() once before the epoch loop, and eval()
        # during epoch-end evaluation without restoring train mode. Keeping
        # 0.7987 dropout active in every epoch prevents this recipe learning.
        # eval() changes dropout only here; autograd and optimization stay active.
        model.train(epoch == 0)
        modes.append("train" if model.training else "eval")
        total_loss = 0.0
        for batch in loader:
            inputs = {key: value.to(device) for key, value in zip(keys, batch[:-1])}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**inputs, labels=batch[-1].to(device)).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite YieldBERT training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach()) * len(batch[-1])
        history.append(total_loss / len(dataset))
        print(f"[train] {output_dir.name} epoch={epoch + 1}/{epochs} "
              f"mode={modes[-1]} loss={history[-1]:.6f}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer.save_pretrained(output_dir)
    training = {"initial_checkpoint": str(checkpoint.resolve()),
                "initial_checkpoint_sha256": sha256(checkpoint / "pytorch_model.bin"),
                "epochs": epochs, "seed": seed, "train_batch_size": train_batch_size,
                "learning_rate": learning_rate, "hidden_dropout_prob": config.hidden_dropout_prob,
                "optimizer": "torch.optim.AdamW", "weight_decay": 0.0, "adam_epsilon": 1e-8,
                "scheduler": "linear", "warmup_steps": 0, "max_grad_norm": 1.0,
                "n_train": len(dataset), "selection": "final_fixed_epoch", "epoch_train_loss": history,
                "recipe": "yieldbert_simpletransformers_0.34.4", "epoch_model_modes": modes,
                "upstream_training_loop": LEGACY_TRAINING_URL}
    write_json(output_dir / "benchmark.json", {
        "version": 1, "model": "yieldbert", "yield_units": "percent", "max_length": max_length,
        "split_identity": split_identity, "training": training,
        "label_transform": {"type": "standardize", "mean": mean, "std": std, "std_ddof": 1},
    })
    # Release training tensors before loading the saved inference checkpoint.
    del model, optimizer, scheduler, loader, dataset, encoded, batch, loss, inputs
    return create_predictor(output_dir, None, device=device, batch_size=batch_size)


def source_jobs(root):
    yields = f"https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/{YIELDS_REVISION}/"
    rxnfp = f"https://raw.githubusercontent.com/rxn4chemistry/rxnfp/{RXNFP_REVISION}/"
    jobs = [(yields + DATA_FILE, root / DATA_FILE)]
    for upstream, name in [
        ("rxn_yields/data.py", "rxn_yields_data.py"),
        ("training_scripts/launch_buchwald_hartwig_training.py", "launch_buchwald_hartwig_training.py"),
        ("nbs/03_results_evaluation_of_buchwald_hartwig_yields_prediction.ipynb", "official_evaluation.ipynb"),
        ("nbs/01_data.ipynb", "official_data.ipynb"),
        ("LICENSE", "rxn_yields_LICENSE"),
    ]:
        jobs.append((yields + upstream, root / "source" / name))
    for upstream, name in [("rxnfp/tokenization.py", "rxnfp_tokenization.py"), ("LICENSE", "rxnfp_LICENSE")]:
        jobs.append((rxnfp + upstream, root / "source" / name))
    jobs.append((rxnfp + "rxnfp/models/transformers/bert_pretrained/vocab.txt", root / "tokenizer/vocab.txt"))
    for name in ("pytorch_model.bin", "config.json"):
        jobs.append((rxnfp + "rxnfp/models/transformers/bert_pretrained/" + name,
                     root / "pretrained/bert_pretrained" / name))
    jobs.append((LEGACY_TRAINING_URL, root / "source/simpletransformers_classification_model_v0.34.4.py"))
    jobs.append(("https://raw.githubusercontent.com/ThilinaRajapakse/simpletransformers/v0.34.4/LICENSE",
                 root / "source/simpletransformers_LICENSE"))
    return jobs


def prepare_assets(root, *, workers=4, repeats=5, seed=42):
    """Prepare MLM weights and thirty index splits over one fixed workbook sheet."""
    import pandas as pd

    root = local_path(root)
    root.mkdir(parents=True, exist_ok=True)
    provenance_path = root / "provenance.json"
    previous = read_json(provenance_path).get("files", {}) if provenance_path.is_file() else {}
    jobs = source_jobs(root)
    def fetch(job):
        url, path = job
        relative = path.relative_to(root).as_posix()
        record = download_file(url, path, previous.get(relative))
        print(f"[asset] {relative}", flush=True)
        return relative, record
    with ThreadPoolExecutor(max_workers=workers) as executor:
        files = dict(executor.map(fetch, jobs))
    write_json(provenance_path, {"version": 1, "repositories": {
        "rxn_yields": {"url": "https://github.com/rxn4chemistry/rxn_yields", "revision": YIELDS_REVISION},
        "rxnfp": {"url": "https://github.com/rxn4chemistry/rxnfp", "revision": RXNFP_REVISION},
        "simpletransformers": {"url": "https://github.com/ThilinaRajapakse/simpletransformers",
                               "revision": "v0.34.4"}}, "files": files})

    workbook = root / DATA_FILE
    reference_path = ROOT / "models/yieldbert/source/bh_smiles_reference.json"
    reference = read_json(reference_path)
    if (reference["source_workbook_sha256"] != sha256(workbook)
            or reference["builder_sha256"] != sha256(root / "source/rxn_yields_data.py")):
        raise ValueError("Frozen chemistry reference does not match the upstream workbook/builder")
    if reference_path.resolve() != (root / "source/bh_smiles_reference.json").resolve():
        shutil.copyfile(reference_path, root / "source/bh_smiles_reference.json")
    frame = pd.read_excel(workbook, sheet_name="FullCV_01")
    if len(frame) != 3955 or build_official_reactions(frame, reference)[:5] != reference["official_example_reactions"]:
        raise ValueError("BH source size or chemistry differs from the frozen reference")
    shutil.copyfile(root / "tokenizer/vocab.txt", root / "pretrained/bert_pretrained/vocab.txt")
    source = {"path": "Dreher_and_Doyle_input_data.xlsx", "format": "buchwald_hartwig",
              "sheet_name": "FullCV_01", "sha256": sha256(workbook), "yield_units": "percent",
              "reaction_reference": "../../source/bh_smiles_reference.json",
              "reaction_reference_sha256": sha256(root / "source/bh_smiles_reference.json")}
    paths = generate_random_splits(root / "data/Buchwald-Hartwig", source, len(frame),
                                   repeats=repeats, seed=seed, dataset="buchwald_hartwig_ahneman")
    # Remove only the superseded generated CSV splits and top-level run manifest.
    legacy = root / "data/buchwald_hartwig"
    if legacy.is_dir():
        shutil.rmtree(legacy)
    (root / "benchmark.json").unlink(missing_ok=True)
    for ratio in ("70_30", "50_50", "30_70", "20_80", "10_90", "05_95"):
        old_directory = root / "data/Buchwald-Hartwig" / ratio
        if old_directory.is_dir():
            shutil.rmtree(old_directory)
    for path in paths:
        specs = read_index_splits(path)
        spec = specs[0]
        print(f"[split] {path.relative_to(root)}: repeats={len(specs)} train={len(spec['row_indices']['train'])} "
              f"test={len(spec['row_indices']['test'])}", flush=True)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare MLM weights and six ratios of random index splits")
    prepare.add_argument("--asset-dir", default=str(ROOT / "models/yieldbert"))
    prepare.add_argument("--workers", type=int, default=4)
    prepare.add_argument("--repeats", type=int, default=5)
    prepare.add_argument("--seed", type=int, default=42, help="Split seeds: seed through seed + repeats - 1")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.repeats < 1 or args.seed < 0:
        parser.error("workers/repeats must be positive and seed must be nonnegative")
    prepare_assets(args.asset_dir, workers=args.workers, repeats=args.repeats, seed=args.seed)


if __name__ == "__main__":
    main()
