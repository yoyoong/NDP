"""HiCLR pretrained fidelity, condition inputs and shared benchmark integration."""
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

from src.benchmark.hiclr import (
    ARCHITECTURE, VARIANT, _bh_input_reference, build_network, collate, encode_reactions, load_pretrained,
)
from src.benchmark.util import (
    YieldData, build_official_reactions, fit_predictor, generate_random_splits, make_predictor,
    read_index_splits, read_json, resolve_runs, sha256, write_json,
)
from src.util.artifacts import ROOT

TINY = {**ARCHITECTURE, "encoder_num_layers": 1, "decoder_num_layers": 1,
        "d_model": 8, "heads": 2, "d_ff": 16, "dropout": 0., "decoder_hidden_size": [8]}
REACTIONS = ["C.N.O.P.CC.CO>>CN", "CC.N.O.P.C.CO>>CCN", "C.N.O.P.C.CO>>CN"]
REFERENCE = {"component_smiles": {x: x for x in ("C", "N", "P", "CC", "CO")},
             "product_smiles": {"CN": "CN", "CCN": "CCN"}, "solvent": "CS(C)=O"}


class HiCLRBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / "outputs/validation"
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory, prefix="hiclr-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prepared = ROOT / "models/hiclr/pretrained/hiclr"
        if not (self.prepared / "vocab.json").is_file():
            self.skipTest("Run python -m src.benchmark.hiclr prepare first")
        self.vocab = read_json(self.prepared / "vocab.json")

    def assets(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(71)
        write_json(self.root / "vocab.json", self.vocab)
        write_json(self.root / "bh_input_reference.json", REFERENCE)
        write_json(self.root / "config.json", {"version": 1, "model": "hiclr", "variant": VARIANT,
            "role": "pretrained_backbone", "revision": "toy", "architecture": TINY,
            **{name + "_sha256": sha256(self.root / name) for name in ("vocab.json", "bh_input_reference.json")}})
        model = build_network(self.vocab, **TINY)
        torch.save(model.encoder.state_dict(), self.root / "pytorch_model.bin")
        return model

    def test_every_released_learned_backbone_tensor_is_loaded(self):
        import torch

        raw = torch.load(ROOT / "models/hiclr/pretrained/model_pretrain_best_mAP.pt", map_location="cpu", weights_only=False)["model"]
        model = build_network(self.vocab)
        report = load_pretrained(model, raw)
        observed = model.encoder.state_dict()
        learned = {key: value for key, value in raw.items() if ".position." not in key and not key.endswith(".mask")}
        self.assertEqual(report["n_loaded_tensors"], len(learned))
        for name, value in learned.items():
            torch.testing.assert_close(observed[name], value, rtol=0, atol=0, msg=name)
        for name, value in raw.items():
            if ".position." in name:
                torch.testing.assert_close(observed[name], value[:, :512], rtol=0, atol=0, msg=name)
            elif name.endswith(".mask"):
                torch.testing.assert_close(observed[name], value[:, :512, :512], rtol=0, atol=0, msg=name)
        del learned["encoder.transformer.0.self_attn.linear_keys.weight"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_pretrained(model, learned)

    def test_special_tokens_and_condition_merge_preserve_all_input_molecules(self):
        tokens, stats = encode_reactions([REACTIONS[0]], self.vocab, REFERENCE)
        stoi = {text: i for i, text in enumerate(self.vocab["src"])}
        self.assertEqual(tokens[0][0], [stoi[x] for x in ["<UNK>", "C", "N"]])
        precursor_tokens = ["<sos>", "C", ".", "N", ".", "P", ".", "C", "C", ".", "C", "O", ".",
                            "C", "S", "(", "C", ")", "=", "O", "<eos>"]
        self.assertEqual(tokens[0][1], [stoi[x] for x in precursor_tokens])
        self.assertEqual(stats, {"n_unknown_tokens": 0, "n_truncated_inputs": 0})
        src, tgt, labels = collate([(tokens[0][0], tokens[0][1], .5), ([54, 58], [2, 58, 3], .8)])
        self.assertEqual(src[-1, 1].item(), 1)
        self.assertEqual(tgt[-1, 1].item(), 1)
        self.assertEqual(tuple(labels.shape), (2,))
        with self.assertRaisesRegex(ValueError, "six common"):
            encode_reactions(["C>>CN"], self.vocab, REFERENCE)
        with self.assertRaisesRegex(ValueError, "absent"):
            encode_reactions([REACTIONS[0].replace("P", "Br")], self.vocab, REFERENCE)

    def test_official_decoder_is_causal_and_pooling_is_a_masked_sum(self):
        import torch

        model = self.assets().eval()
        tokens, _ = encode_reactions(REACTIONS[:2], self.vocab, REFERENCE)
        src, tgt, _ = collate([(a, b, 0.) for a, b in tokens])
        _, memory, pooled = model.encoder.encoder(src)
        expected = (memory * src.ne(1).unsqueeze(-1)).sum(0)
        torch.testing.assert_close(pooled, expected)
        first = model.encoder(src, tgt)[0]
        changed = tgt.clone()
        changed[-3, :] = self.vocab["tgt"].index("N")
        second = model.encoder(src, changed)[0]
        torch.testing.assert_close(first[:-3], second[:-3], rtol=0, atol=0)
        # Custom upstream LayerNorm uses sample std, unlike nn.LayerNorm.
        norm = model.encoder.encoder.layer_norm
        x = torch.arange(8, dtype=torch.float32).reshape(1, 8)
        torch.testing.assert_close(norm(x), (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6))

    def test_real_finetuning_reload_percentage_units_and_asset_guards(self):
        import torch

        original = self.assets()
        data = YieldData(self.root / "train.csv", pd.DataFrame(), REACTIONS, np.array([10., 70., 95.]), "percent")
        output = self.root / "trained"
        with redirect_stdout(StringIO()):
            predictor = fit_predictor("hiclr", self.root, data, device="cpu", batch_size=2, output_dir=output,
                                      epochs=2, train_batch_size=2, split_identity="toy-split")
        checkpoint = read_json(output / "benchmark.json")
        training = checkpoint["training"]
        self.assertEqual(checkpoint["split_identity"], "toy-split")
        self.assertEqual((training["learning_rate"], training["encoder_learning_rate"]), (.001, .0001))
        self.assertFalse(training["paper_condition_adapter"])
        self.assertEqual(training["selection"], "final_fixed_epoch")
        self.assertTrue(np.isfinite(training["epoch_train_loss"]).all())
        for key in ["encoder.transformer.0.self_attn.linear_keys.weight", "decoder.transformer_layers.0.self_attn.linear_query.weight"]:
            self.assertFalse(torch.equal(original.encoder.state_dict()[key], predictor.model.encoder.state_dict()[key]))
        predictions = predictor.predict(REACTIONS)
        restored = make_predictor("hiclr", output, None, device="cpu", batch_size=2)
        np.testing.assert_array_equal(predictions, restored.predict(REACTIONS))
        with torch.no_grad():
            restored.model.decoder.output.weight.zero_()
            restored.model.decoder.output.bias.fill_(1.2)
        np.testing.assert_allclose(restored.predict(REACTIONS), 120., rtol=1e-6)
        with self.assertRaises(FileExistsError):
            fit_predictor("hiclr", self.root, data, device="cpu", batch_size=2, output_dir=output)
        with self.assertRaisesRegex(ValueError, "pretrained_backbone"):
            fit_predictor("hiclr", output, data, device="cpu", batch_size=2, output_dir=self.root / "other")
        with (output / "bh_input_reference.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            make_predictor("hiclr", output, None, device="cpu", batch_size=2)

    def test_common_task_trains_and_reevaluates_two_independent_folds(self):
        from src.benchmark.yield_prediction import main

        self.assets()
        pd.DataFrame({"reaction_smiles": REACTIONS * 4, "yield": [10., 70., 95.] * 4}).to_csv(self.root / "data.csv", index=False)
        path = generate_random_splits(self.root, {"path": "data.csv", "format": "csv", "yield_units": "percent",
                                      "sha256": sha256(self.root / "data.csv")}, 12,
                                      train_percentages=(50,), repeats=2, dataset="toy")[0]
        common = ["--model", "hiclr", "--split-json", str(path), "--cpu", "--cpu-threads", "1", "--batch-size", "2"]
        with redirect_stdout(StringIO()):
            main(common + ["--checkpoint", str(self.root), "--epochs", "1", "--train-batch-size", "2",
                           "--checkpoint-dir", str(self.root / "weights"), "--output-dir", str(self.root / "results")])
            main(common + ["--mode", "evaluate", "--checkpoint", str(self.root / "weights/{run}"),
                           "--output-dir", str(self.root / "reload")])
        first, second = pd.read_csv(self.root / "results/metrics.csv"), pd.read_csv(self.root / "reload/metrics.csv")
        np.testing.assert_array_equal(first[["r2", "mae", "rmse"]], second[["r2", "mae", "rmse"]])
        self.assertEqual(len(first), 2)
        self.assertEqual(pd.read_csv(self.root / "results/metrics_summary.csv").iloc[0]["n_runs"], 2)
        for run in read_index_splits(path):
            metadata = read_json(self.root / "weights" / run["name"] / "benchmark.json")
            self.assertEqual(metadata["split_identity"], run["identity"])
            self.assertEqual(metadata["training"]["n_train"], 6)

    def test_shared_defaults_expand_all_five_repetitions(self):
        from src.benchmark.yield_prediction import main

        path = generate_random_splits(self.root, {"path": "data.csv"}, 100, train_percentages=(70,), repeats=5, dataset="toy")[0]
        frame, torch = Mock(), Mock()
        frame.to_string.return_value = "summary"
        torch.cuda.is_available.return_value = False
        def score(run, args, device):
            self.assertEqual((args.epochs, args.train_batch_size, args.batch_size), (200, 32, 32))
            return {"model": "hiclr", "run": run["name"], "ratio": "70_30", "split": "test", "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": SimpleNamespace(DataFrame=lambda rows: frame)}), \
             patch("src.benchmark.yield_prediction.evaluate_run", side_effect=score) as evaluator, \
             patch("src.benchmark.yield_prediction.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "hiclr", "--checkpoint", str(self.root), "--split-json", str(path),
                  "--cpu", "--output-dir", str(self.root / "results")])
        self.assertEqual(evaluator.call_count, 5)

    def test_all_bh_rows_align_by_identity_and_thirty_splits_match_other_models(self):
        data = ROOT / "models/hiclr/data/Buchwald-Hartwig"
        frame = pd.read_excel(data / "Dreher_and_Doyle_input_data.xlsx", sheet_name="FullCV_01")
        reactions = build_official_reactions(frame, read_json(ROOT / "models/hiclr/source/bh_smiles_reference.json"))
        # Deliberately reorder the released data to rule out positional alignment.
        official = pd.read_csv(data / "official_processed.csv").sample(frac=1, random_state=7)
        reference, labels, _ = _bh_input_reference(reactions, official)
        np.testing.assert_allclose(labels, frame.Output, rtol=0, atol=1e-4)
        self.assertEqual(reference, read_json(self.prepared / "bh_input_reference.json"))
        tokens, stats = encode_reactions(reactions, self.vocab, reference)
        self.assertEqual(len(tokens), 3955)
        self.assertEqual(stats, {"n_unknown_tokens": 0, "n_truncated_inputs": 0})
        paths = sorted(data.glob("split_*_random_5.json"))
        self.assertEqual(len(paths), 6)
        for path in paths:
            observed = read_index_splits(path)
            for model in ("yieldbert", "ua_gnn", "t5chem", "reamvp"):
                expected = read_index_splits(ROOT / "models" / model / "data/Buchwald-Hartwig" / path.name)
                for a, b in zip(observed, expected):
                    self.assertEqual(a["row_indices"], b["row_indices"])
                    self.assertEqual(a["identity"], b["identity"])
        self.assertEqual(len(resolve_runs(split_json=paths, model="hiclr", checkpoint=self.prepared)), 30)


if __name__ == "__main__":
    unittest.main()
