"""YieldBERT asset preparation and prediction with official BERT checkpoints.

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

from src.benchmark.util import download_file, read_json, sha256, write_json
from src.util.artifacts import ROOT, local_path


YIELDS_REVISION = "d9e6b87ce1b881978490d68bfc00021e3b48127a"
RXNFP_REVISION = "6fd48f4927c2178555cc5d71dbfb225fb178f43c"
DATA_FILE = "data/Buchwald-Hartwig/Dreher_and_Doyle_input_data.xlsx"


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
            raise ValueError("YieldBERT needs checkpoint benchmark.json or the original training train.csv "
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
                         "label_std": self.std, "label_std_ddof": 1, "n_truncated_inputs": 0}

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
    for index in range(1, 11):
        split = f"FullCV_{index:02d}_split_2768"
        prefix = f"trained_models/buchwald_hartwig/{split}/checkpoint-1730-epoch-10/"
        for name in ("pytorch_model.bin", "config.json", "model_args.json", "special_tokens_map.json", "tokenizer_config.json"):
            jobs.append((yields + prefix + name, root / "checkpoints/buchwald_hartwig" / split / "checkpoint-1730-epoch-10" / name))
    return jobs


def official_reference(source):
    """Capture the rounded published notebook results as a reproduction check."""
    import re

    notebook = read_json(source)
    result = {}
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            text = "".join(output.get("text", []))
            for name, r2, rmse, mae in re.findall(
                r"(FullCV_\d+) \| R2 ([\d.]+) \| RMSE ([\d.]+) \| MAE ([\d.]+)", text,
            ):
                result[name] = {"r2": float(r2), "mae": float(mae), "rmse": float(rmse)}
    return result


def build_official_reactions(frame, reference):
    """Preserve the original RDKit strings using a small frozen molecule catalog.

    The catalog was generated with the upstream builder and RDKit 2020.03.2,
    and checked against all five published example reactions. It avoids requiring
    an obsolete Python/RDKit environment just to serialize this finite HTE space.
    """
    canonical = reference["canonical_smiles"]
    result = []
    for row in frame.to_dict("records"):
        left = [canonical[row["Aryl halide"]], reference["amine"], reference["catalyst"],
                canonical[row["Ligand"]], canonical[row["Base"]], canonical[row["Additive"]]]
        result.append(".".join(left) + ">>" + reference["product_by_aryl_halide"][row["Aryl halide"]])
    return result


def prepare_assets(root, *, workers=4):
    """Download pinned BH weights and export their paired original train/test CSVs."""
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
        "rxnfp": {"url": "https://github.com/rxn4chemistry/rxnfp", "revision": RXNFP_REVISION}}, "files": files})

    workbook = root / DATA_FILE
    reference_path = ROOT / "models/yieldbert/source/bh_smiles_reference.json"
    reference = read_json(reference_path)
    if (reference["source_workbook_sha256"] != sha256(workbook)
            or reference["builder_sha256"] != sha256(root / "source/rxn_yields_data.py")):
        raise ValueError("Frozen chemistry reference does not match the upstream workbook/builder")
    if reference_path.resolve() != (root / "source/bh_smiles_reference.json").resolve():
        shutil.copyfile(reference_path, root / "source/bh_smiles_reference.json")
    runs = []
    for index in range(1, 11):
        name = f"FullCV_{index:02d}"
        frame = pd.read_excel(workbook, sheet_name=name)
        if len(frame) != 3955:
            raise ValueError(f"Expected 3955 official BH experiments in {name}, got {len(frame)}")
        reactions = build_official_reactions(frame, reference)
        if index == 1 and reactions[:5] != reference["official_example_reactions"]:
            raise ValueError("Reaction strings differ from the original published examples")
        table = pd.DataFrame({
            "row_id": np.arange(len(frame)), "reaction_smiles": reactions,
            "reactants": frame["Aryl halide"].astype(str) + ".Cc1ccc(N)cc1",
            "product": [value.split(">>")[1] for value in reactions],
            "catalyst": reference["catalyst"], "ligand": frame["Ligand"], "base": frame["Base"],
            "additive": frame["Additive"], "yield": frame["Output"],
        })
        data_dir = root / "data/buchwald_hartwig" / name
        data_dir.mkdir(parents=True, exist_ok=True)
        # The original one-based boundary 2768 corresponds to iloc[:2767].
        train, test = table.iloc[:2767], table.iloc[2767:]
        for stage, data in (("train", train), ("test", test)):
            data.to_csv(data_dir / f"{stage}.csv", index=False)
        split_dir = f"{name}_split_2768"
        checkpoint = root / "checkpoints/buchwald_hartwig" / split_dir / "checkpoint-1730-epoch-10"
        shutil.copyfile(root / "tokenizer/vocab.txt", checkpoint / "vocab.txt")
        metadata = {
            "version": 1, "model": "yieldbert", "run": name, "dataset": "buchwald_hartwig_ahneman",
            "yield_units": "percent", "max_length": 300,
            "label_transform": {"type": "standardize", "mean": float(train["yield"].mean()),
                                "std": float(train["yield"].std(ddof=1)), "std_ddof": 1},
            "data_sha256": {stage: sha256(data_dir / f"{stage}.csv") for stage in ("train", "test")},
            "split": {"method": "official_random_70_30", "sheet": name, "train": 2767,
                      "val": 0, "test": 1188, "zero_based_boundary": 2767},
            "source_revision": YIELDS_REVISION, "source_workbook_sha256": sha256(workbook),
            "reaction_builder": "official rxn_yields.data.generate_buchwald_hartwig_rxns frozen molecule catalog",
            "rdkit_version": reference["rdkit_version"],
            "chemistry_reference_sha256": sha256(reference_path),
        }
        write_json(checkpoint / "benchmark.json", metadata)
        write_json(data_dir / "benchmark_data.json", metadata)
        runs.append({"name": name, "checkpoint": checkpoint.relative_to(root).as_posix(),
                     "data_dir": data_dir.relative_to(root).as_posix()})
        print(f"[data] {name}: train={len(train)}, test={len(test)}", flush=True)
    manifest = {"version": 1, "model": "yieldbert", "dataset": "buchwald_hartwig_ahneman",
                "yield_units": "percent", "runs": runs}
    write_json(root / "benchmark.json", manifest)
    write_json(root / "official_reference.json", official_reference(root / "source/official_evaluation.ipynb"))
    print(f"Prepared manifest: {root / 'benchmark.json'}", flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Download official BH assets and export ten original splits")
    prepare.add_argument("--asset-dir", default=str(ROOT / "models/yieldbert"))
    prepare.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    prepare_assets(args.asset_dir, workers=args.workers)


if __name__ == "__main__":
    main()
