"""T5Chem input fidelity, pretrained loading and label-free regression checks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.benchmark.t5chem import (
    _components, _encode, _load_model, build_input_reference, format_bh_input,
)
from src.benchmark.util import (
    YieldData, build_official_reactions, fit_predictor, generate_random_splits, make_predictor,
    read_index_splits, read_json, resolve_runs, sha256, write_json,
)
from src.util.artifacts import ROOT


class T5ChemBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / "outputs/validation"
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory, prefix="t5chem-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.reactions = ["C.N.O.P.O.C>>CN", "CC.N.O.P.C.C>>CCN"]
        self.official = ["C.N>P.C.O.O>CN", "CC.N>P.C.C.O>CCN"]
        self.reference = build_input_reference(self.reactions, self.official)

    def assets(self):
        import torch
        from transformers import T5Config, T5ForConditionalGeneration

        torch.set_num_threads(1)
        torch.manual_seed(5)
        base = ["<s>", "</s>", "<unk>", "<pad>", "<mask>"] + sorted(set("CON.c1()[]=#-<>PBrH23456@"))
        (self.root / "vocab.txt").write_text("\n".join(base) + "\n")
        config = T5Config(vocab_size=100, d_model=16, d_ff=32, d_kv=8, num_heads=2,
                          num_layers=1, num_decoder_layers=1, pad_token_id=3,
                          decoder_start_token_id=3, eos_token_id=1, task_type="pretrain", tokenizer="simple")
        model = T5ForConditionalGeneration(config)
        model.save_pretrained(self.root)
        reference_path = self.root / "input.json"
        write_json(reference_path, self.reference)
        write_json(self.root / "adapter_config.json", {"version": 1, "model": "t5chem",
            "input_reference": reference_path.name, "input_reference_sha256": sha256(reference_path),
            "max_source_length": 500})
        return model

    def test_pretrained_encoder_and_decoder_load_without_replacement(self):
        import torch

        original = self.assets()
        loaded, _ = _load_model(self.root, initialize_head=True)
        state = original.state_dict()
        for name, value in loaded.state_dict().items():
            if not name.startswith("lm_head."):
                torch.testing.assert_close(value, state[name], rtol=0, atol=0, msg=name)
        self.assertIsInstance(loaded.lm_head, torch.nn.Sequential)
        self.assertIsNotNone(loaded.lm_head[0].bias)
        self.assertEqual(tuple(loaded.lm_head[0].weight.shape), (2, 16))

    def test_character_ids_prefix_and_padding_match_the_official_tokenizer(self):
        self.assets()
        _, tokenizer = _load_model(self.root, initialize_head=True)
        self.assertEqual(tokenizer.convert_tokens_to_ids("unseen-token"), tokenizer.unk_token_id)
        self.assertEqual(tokenizer.convert_tokens_to_ids("Yield:"), tokenizer.vocab_size + 9)
        examples, truncated = _encode(tokenizer, self.reactions, self.reference, 500)
        for source, encoded in zip(self.official, examples):
            expected = [tokenizer.convert_tokens_to_ids("Yield:")] + [tokenizer.vocab.stoi[char] for char in source]
            self.assertEqual(encoded["input_ids"], expected)
            self.assertEqual(encoded["attention_mask"], [1] * len(expected))
        self.assertEqual(truncated, 0)
        shortened, truncated = _encode(tokenizer, self.reactions, self.reference, 8)
        self.assertEqual(truncated, 2)
        self.assertEqual([len(row["input_ids"]) for row in shortened], [8, 8])

    def test_kl_loss_and_inference_without_labels_match_upstream_predictions(self):
        import torch

        self.assets()
        model, tokenizer = _load_model(self.root, initialize_head=True)
        model.eval()
        examples, _ = _encode(tokenizer, self.reactions, self.reference, 500)
        inputs = tokenizer.pad(examples, padding=True, return_tensors="pt")
        labels = torch.tensor([[0.], [100.]])
        with torch.no_grad():
            log_probabilities = model(**inputs, use_cache=False).logits
            output = model(**inputs, labels=labels, use_cache=False)
            changed_labels = model(**inputs, labels=torch.full_like(labels, 40.), use_cache=False)
        expected_targets = torch.cat([1 - labels / 100, labels / 100], dim=1)
        expected_loss = torch.nn.functional.kl_div(log_probabilities, expected_targets, reduction="batchmean")
        torch.testing.assert_close(output.loss, expected_loss)
        torch.testing.assert_close(output.logits, changed_labels.logits)
        torch.testing.assert_close(output.logits, log_probabilities[:, 1].exp() * 100)

    def test_training_saves_portable_checkpoint_and_reloads_identical_predictions(self):
        import torch

        self.assets()
        labels = np.array([-3., 25., 75., 103.])
        reactions = self.reactions * 2
        train = YieldData(self.root / "train.csv", pd.DataFrame(), reactions, labels, "percent")
        output = self.root / "trained"
        Model, _, _ = _components()
        forward = Model.forward
        modes = []
        def track_mode(model, *args, **kwargs):
            if kwargs.get("labels") is not None:
                modes.append((model.training, torch.is_grad_enabled()))
            return forward(model, *args, **kwargs)
        with patch.object(Model, "forward", track_mode):
            predictor = fit_predictor("t5chem", self.root, train, device="cpu", batch_size=2,
                                      output_dir=output, epochs=2, train_batch_size=2,
                                      split_identity="toy-split")
        self.assertEqual(modes, [(True, True)] * 4)
        metadata = read_json(output / "benchmark.json")
        self.assertEqual(metadata["label_transform"]["type"], "soft_label_percent")
        self.assertEqual(metadata["training"]["n_clipped_training_labels"], 2)
        self.assertEqual(metadata["training"]["selection"], "final_fixed_epoch")
        self.assertEqual(metadata["split_identity"], "toy-split")
        self.assertTrue(np.isfinite(metadata["training"]["epoch_train_loss"]).all())
        predictions = predictor.predict(reactions)
        self.assertTrue(((predictions >= 0) & (predictions <= 100)).all())
        loaded = make_predictor("t5chem", output, None, device="cpu", batch_size=2)
        np.testing.assert_array_equal(predictions, loaded.predict(reactions))
        self.assertEqual(loaded.checkpoint_sha256, sha256(output / "pytorch_model.bin"))
        self.assertEqual(read_json(output / "adapter_config.json")["input_reference"], "bh_input_reference.json")
        with self.assertRaises(FileExistsError):
            fit_predictor("t5chem", self.root, train, device="cpu", batch_size=2, output_dir=output)
        with self.assertRaisesRegex(ValueError, "PubChem-pretrained"):
            fit_predictor("t5chem", output, train, device="cpu", batch_size=2, output_dir=self.root / "other")
        with (output / "bh_input_reference.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            make_predictor("t5chem", output, None, device="cpu", batch_size=2)

    def test_input_reference_preserves_dative_bonds_and_rejects_inconsistent_rows(self):
        self.assertFalse(self.reference["contains_labels"])
        self.assertEqual([format_bh_input(text, self.reference) for text in self.reactions], self.official)
        dative = [text.replace("P.C", "P->[Pd]<-N.C") for text in self.official]
        reference = build_input_reference(self.reactions, dative)
        self.assertEqual([format_bh_input(text, reference) for text in self.reactions], dative)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            build_input_reference(self.reactions, [self.official[0], self.official[1].replace("P.C", "N.C")])
        with self.assertRaisesRegex(ValueError, "cannot represent"):
            format_bh_input("Cl.N.O.P.O.C>>CN", self.reference)

    def test_shared_cli_uses_t5chem_recipe_and_runs_all_five_repetitions(self):
        from src.benchmark.yield_prediction import main

        path = generate_random_splits(self.root, {"path": "source.csv"}, 100,
                                      train_percentages=(70,), repeats=5, dataset="toy")[0]
        frame = Mock()
        frame.to_string.return_value = "summary"
        torch = Mock()
        torch.cuda.is_available.return_value = False
        def score(run, args, device):
            self.assertEqual((args.epochs, args.train_batch_size, args.batch_size), (100, 32, 64))
            self.assertEqual(device, "cpu")
            return {"model": "t5chem", "run": run["name"], "ratio": "70_30", "split": "test",
                    "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": SimpleNamespace(DataFrame=lambda rows: frame)}), \
             patch("src.benchmark.yield_prediction.evaluate_run", side_effect=score) as evaluator, \
             patch("src.benchmark.yield_prediction.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "t5chem", "--checkpoint", str(self.root), "--split-json", str(path),
                  "--cpu", "--output-dir", str(self.root / "results")])
        self.assertEqual(evaluator.call_count, 5)

    def test_prepared_bh_inputs_and_split_identities_match_the_sources(self):
        data_dir = ROOT / "models/t5chem/data/Buchwald-Hartwig"
        if not (data_dir / "split_70_30_random_5.json").is_file():
            self.skipTest("Run python -m src.benchmark.t5chem prepare for the BH integration check")
        frame = pd.read_excel(data_dir / "Dreher_and_Doyle_input_data.xlsx", sheet_name="FullCV_01")
        chemistry = read_json(ROOT / "models/t5chem/source/bh_smiles_reference.json")
        reference = read_json(ROOT / "models/t5chem/source/bh_input_reference.json")
        expected = [line.rsplit(" ", 1)[0] for line in (data_dir / "official_reactions.txt").read_text().splitlines()]
        raw = build_official_reactions(frame, chemistry)
        self.assertEqual([format_bh_input(text, reference) for text in raw], expected)
        paths = list(data_dir.glob("split_*_random_5.json"))
        for path in paths:
            current = read_index_splits(path)
            bert = read_index_splits(ROOT / "models/yieldbert/data/Buchwald-Hartwig" / path.name)
            self.assertEqual(len(current), 5)
            for a, b in zip(current, bert):
                self.assertEqual(a["identity"], b["identity"])
                self.assertEqual(a["row_indices"], b["row_indices"])
        self.assertEqual(len(resolve_runs(split_json=paths, model="t5chem", checkpoint=self.root)), 30)


if __name__ == "__main__":
    unittest.main()
