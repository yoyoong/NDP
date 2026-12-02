"""ReaMVP input fidelity, DGL parity, pretrained loading and task integration."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.benchmark.reamvp import (
    ARCHITECTURE, STATE_KEYS, _collate, archive_molecules, build_network, encode_reactions,
    graph_bank, load_components, load_graph_cache, reaction_components, read_graph_archive, save_graph_cache,
)
from src.benchmark.util import (
    YieldData, fit_predictor, generate_random_splits, make_predictor, read_index_splits,
    read_json, resolve_runs, sha256, write_json,
)
from src.util.artifacts import ROOT

TINY = {**ARCHITECTURE, "smiles_embed_size": 8, "smiles_hidden_dim": 4,
        "geo_hidden_dim": 4, "geo_filters": 4, "geo_interactions": 2, "geo_gaussians": 5,
        "geo_rnn_hidden_dim": 4}
REACTIONS = ["C.CC.O.C.CO.C>>CO", "CC.C.O.CC.C.C>>CO", "CO.C.O.C.CC.C>>CC"]


def toy_catalog():
    rng = np.random.default_rng(32)
    catalog = {}
    for name, n in [("C", 1), ("O", 1), ("CC", 2), ("CO", 3)]:
        src, dst = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        catalog[name] = {"features": rng.random((n, 133)).astype(np.float32),
                         "positions": rng.random((n, 3)).astype(np.float32),
                         "src": src.reshape(-1), "dst": dst.reshape(-1)}
    return catalog


def original_model(settings):
    """Execute the unchanged upstream model classes with reference DGL ops."""
    import torch
    import torch.nn as nn
    import dgl
    from dgl.nn.pytorch import GraphConv, AvgPooling
    from models.reamvp.source.rnn import EmbedLSTMSMILES, EmbedGRUSMILES, GeoLSTM, GeoGRU, MLP

    context = {"torch": torch, "nn": nn, "F": torch.nn.functional,
               "Embedding": nn.Embedding, "Linear": nn.Linear, "ModuleList": nn.ModuleList,
               "Sequential": nn.Sequential, "GraphConv": GraphConv, "AvgPooling": AvgPooling,
               # The mass buffer is unused; the real checkpoint overwrites it.
               "ase": SimpleNamespace(data=SimpleNamespace(atomic_masses=np.zeros(119))),
               "EmbedLSTMSMILES": EmbedLSTMSMILES, "EmbedGRUSMILES": EmbedGRUSMILES,
               "GeoLSTM": GeoLSTM, "GeoGRU": GeoGRU, "MLP": MLP, "optim": torch.optim}
    for name, selected in [("schnet.py", None), ("reaction.py", {"ReactionSLModel", "FinetuneModel"})]:
        path = ROOT / "models/reamvp/source" / name
        nodes = [node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.ClassDef) and (selected is None or node.name in selected)]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), context)
    c = settings
    args = SimpleNamespace(smiles_use_lstm=True, smiles_use_bidirectional=True,
        smiles_embed_size=c["smiles_embed_size"], smiles_hidden_dim=c["smiles_hidden_dim"],
        smiles_n_layer=c["smiles_layers"], smiles_dropout=c["smiles_dropout"], vocab_size=c["vocab_size"],
        sch_n_interaction=c["geo_interactions"], sch_hidden_dim=c["geo_hidden_dim"],
        sch_n_gaussian=c["geo_gaussians"], sch_n_filter=c["geo_filters"], sch_cutoff=c["geo_cutoff"],
        rnn_use_lstm=True, rnn_use_bidirectional=True, rnn_hidden_dim=c["geo_rnn_hidden_dim"],
        rnn_n_layer=c["geo_rnn_layers"], rnn_dropout=c["geo_rnn_dropout"], device="cpu",
        predictor_bn=0, predictor_num_layers=c["predictor_layers"], predictor_dropout=c["predictor_dropout"],
        predictor_lr_scale=1., smiles_lr_scale=1., rnn_lr_scale=1., geo_lr_scale=1.,
        data_type="rnn_geo", mlp_only=0, supervised=1, opt="adam", lr=.001, weight_decay=0.,
        lr_type="step", milestones=[100], gamma=.3)
    return context["FinetuneModel"](args)


class ReaMVPBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / "outputs/validation"
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory, prefix="reamvp-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        if not (ROOT / "models/reamvp/source/rnn.py").is_file():
            self.skipTest("Run python -m src.benchmark.reamvp prepare first")

    def assets(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.vocab = read_json(ROOT / "models/reamvp/pretrained/rnn_geo/vocab.json")
        self.catalog = toy_catalog()
        cache = self.root / "molecules.npz"
        save_graph_cache(self.catalog, cache)
        write_json(self.root / "vocab.json", self.vocab)
        write_json(self.root / "config.json", {"version": 1, "model": "reamvp", "variant": "rnn_geo",
            "role": "pretrained_stage2", "architecture": TINY, "vocab": "vocab.json",
            "vocab_sha256": sha256(self.root / "vocab.json"), "graph_cache": cache.name,
            "graph_cache_sha256": sha256(cache)})
        model = build_network(**TINY)
        modules = (model.SMILESRNNModel, model.GeoModel, model.GeoRNNModel, model.Predictor)
        torch.save({key: module.state_dict() for key, module in zip(STATE_KEYS, modules)},
                   self.root / "pytorch_model.bin")
        return model

    def test_all_branches_and_supervised_predictor_are_loaded_exactly(self):
        import torch

        original = self.assets()
        restored = build_network(**TINY)
        load_components(restored, torch.load(self.root / "pytorch_model.bin", weights_only=True))
        for name, value in original.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0, msg=name)
        self.assertEqual(tuple(restored.SMILESRNNModel.rnn.weight_ih_l0.shape), (16, 8))
        self.assertEqual(tuple(restored.Predictor.fc[0].weight.shape), (16, 16))
        broken = torch.load(self.root / "pytorch_model.bin", weights_only=True)
        del broken["predictor_state_dict"]["fc.0.weight"]
        with self.assertRaises(RuntimeError):
            load_components(restored, broken)

    def test_native_outputs_and_every_parameter_gradient_match_upstream_dgl(self):
        import torch
        try:
            import dgl
        except ImportError:
            self.skipTest("Install DGL 1.1.3 only for optional upstream numerical parity")
        model = self.assets().double().eval()
        reference = original_model(TINY)
        modules = (reference.SMILESRNNModel, reference.GeoModel, reference.GeoRNNModel, reference.Predictor)
        actual_modules = (model.SMILESRNNModel, model.GeoModel, model.GeoRNNModel, model.Predictor)
        for source, destination in zip(actual_modules, modules):
            destination.double().eval().load_state_dict(source.state_dict())
        def molecule(name):
            g = self.catalog[name]
            graph = dgl.graph((g["src"], g["dst"]), num_nodes=len(g["features"]))
            graph.ndata["feature"] = torch.tensor(g["features"], dtype=torch.float64)
            graph.ndata["position"] = torch.tensor(g["positions"], dtype=torch.float64)
            return graph
        original_graphs = dgl.batch([molecule(name) for reaction in REACTIONS for name in reaction_components(reaction)])
        bank, indices = graph_bank(self.catalog, REACTIONS, "cpu")
        bank = {key: value.double() if value.is_floating_point() else value for key, value in bank.items()}
        bank["out_norm"] = torch.bincount(bank["src"], minlength=len(bank["features"])).double().pow(-.5)
        bank["in_norm"] = torch.bincount(bank["dst"], minlength=len(bank["features"])).double().pow(-.5)
        tokens, _ = encode_reactions(REACTIONS, self.vocab)
        ids, lengths, molecule_indices, _ = _collate([(t, i, 0) for t, i in zip(tokens, indices)])
        expected_sequence = reference.SMILESRNNModel(ids, lengths)
        expected_geometry = reference.GeoModel(original_graphs)
        expected_geometry = reference.GeoRNNModel(expected_geometry, torch.tensor([7] * len(REACTIONS)))
        expected = reference.Predictor(torch.cat([expected_sequence, expected_geometry], 1)).reshape(-1)
        observed = model(ids, lengths, bank, molecule_indices)
        torch.testing.assert_close(observed, expected, rtol=1e-9, atol=1e-11)
        observed.square().sum().backward()
        expected.square().sum().backward()
        for actual, original in zip(actual_modules, modules):
            params = dict(original.named_parameters())
            for name, value in actual.named_parameters():
                self.assertIsNotNone(value.grad, name)
                torch.testing.assert_close(value.grad, params[name].grad, rtol=1e-7, atol=1e-10, msg=name)

    def test_inert_graph_extraction_matches_every_official_dgl_graph(self):
        try:
            import dgl
        except ImportError:
            self.skipTest("Install DGL 1.1.3 only for optional upstream graph extraction parity")
        source = ROOT / "models/reamvp/data/Buchwald-Hartwig/official_BH_graphs.pt"
        extracted = archive_molecules(read_graph_archive(source))
        with source.open("rb") as handle:
            reference = pickle.load(handle)[2]
        self.assertEqual(len(extracted), 51)
        for name, (_, graph) in reference.items():
            src, dst = graph.edges(order="eid")
            for key, expected in {"features": graph.ndata["feature"], "positions": graph.ndata["position"],
                                  "src": src, "dst": dst}.items():
                np.testing.assert_array_equal(extracted[name][key], expected.numpy())

    def test_tokenization_preserves_roles_special_ids_and_original_padding(self):
        self.assets()
        tokens, statistics = encode_reactions([REACTIONS[0]], self.vocab)
        # BOS C.CC SEP O.C.CO.C SEP CO EOS, including dots inside each role.
        strings = ["BOS", "C", ".", "C", "C", "SEP", "O", ".", "C", ".", "C", "O", ".", "C", "SEP", "C", "O", "EOS"]
        self.assertEqual(tokens[0], [self.vocab[token] for token in strings])
        self.assertEqual(statistics, {"n_truncated_inputs": 0, "n_unknown_tokens": 0})
        indices = __import__("torch").zeros((2, 7), dtype=__import__("torch").long)
        ids, lengths, _, _ = _collate([(tokens[0], indices[0], 0), ([1, 2], indices[1], 0)])
        self.assertEqual(ids[1, 2:].tolist(), [0] * (len(tokens[0]) - 2))
        self.assertEqual(self.vocab["PAD"], 4)
        long = "C" * 600 + ".C.O.C.CO.C>>CO"
        encoded, stat = encode_reactions([long], self.vocab)
        self.assertEqual((len(encoded[0]), encoded[0][-1], stat["n_truncated_inputs"]), (512, self.vocab["EOS"], 1))
        with self.assertRaisesRegex(ValueError, "six reactant"):
            encode_reactions(["C.O>>CO"], self.vocab)

    def test_training_fraction_scale_all_epoch_modes_and_portable_reload(self):
        import torch

        self.assets()
        train = YieldData(self.root / "train.csv", pd.DataFrame(), REACTIONS, np.array([0., 20., 100.]), "percent")
        build = build_network
        modes = []
        def record(**settings):
            model = build(**settings)
            model.register_forward_pre_hook(lambda module, inputs: modes.append((module.training, torch.is_grad_enabled())))
            return model
        with patch("src.benchmark.reamvp.build_network", side_effect=record):
            predictor = fit_predictor("reamvp", self.root, train, device="cpu", batch_size=2,
                                      output_dir=self.root / "trained", epochs=2, train_batch_size=2,
                                      split_identity="toy-identity")
        self.assertEqual(modes, [(True, True)] * 4)
        saved = read_json(self.root / "trained/benchmark.json")
        self.assertEqual(saved["label_transform"], {"type": "fraction", "scale": 100.})
        self.assertEqual(saved["training"]["pretrained_modules_loaded"], list(STATE_KEYS))
        self.assertEqual(saved["training"]["n_train"], 3)
        self.assertEqual(saved["training"]["learning_rate"], .001)
        self.assertEqual(saved["split_identity"], "toy-identity")
        initial = predictor.predict(REACTIONS)
        unrelated = YieldData(self.root, pd.DataFrame(), REACTIONS, np.array([900, 900, 900]), "percent")
        reloaded = make_predictor("reamvp", self.root / "trained", unrelated, device="cpu", batch_size=2)
        np.testing.assert_array_equal(initial, reloaded.predict(REACTIONS))
        self.assertTrue((self.root / "trained/molecule_graphs.npz").is_file())
        self.assertEqual(predictor.checkpoint_sha256, reloaded.checkpoint_sha256)
        with self.assertRaisesRegex(ValueError, "pretrained_stage2"):
            fit_predictor("reamvp", self.root / "trained", train, device="cpu", batch_size=2,
                          output_dir=self.root / "wrong", epochs=1)
        (self.root / "trained/vocab.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            make_predictor("reamvp", self.root / "trained", None, device="cpu", batch_size=2)

    def test_common_task_trains_and_reevaluates_two_real_tiny_models(self):
        from src.benchmark.yield_prediction import main

        self.assets()
        source = self.root / "source.csv"
        pd.DataFrame({"reaction_smiles": [REACTIONS[0], REACTIONS[1]] * 4,
                      "yield": [5, 15, 30, 40, 55, 65, 85, 95]}).to_csv(source, index=False)
        path = generate_random_splits(self.root, {"path": source.name, "format": "csv",
            "yield_units": "percent", "sha256": sha256(source)}, 8,
            train_percentages=(50,), repeats=2, dataset="toy")[0]
        common = ["--model", "reamvp", "--split-json", str(path), "--cpu", "--cpu-threads", "1"]
        with redirect_stdout(StringIO()):
            main([*common, "--checkpoint", str(self.root), "--mode", "train-eval", "--epochs", "2",
                  "--train-batch-size", "2", "--batch-size", "2", "--checkpoint-dir", str(self.root / "checkpoints"),
                  "--output-dir", str(self.root / "results")])
            main([*common, "--checkpoint", str(self.root / "checkpoints/{run}"), "--mode", "evaluate",
                  "--batch-size", "2", "--output-dir", str(self.root / "reevaluated")])
        original = read_json(self.root / "results/metrics.json")
        reloaded = read_json(self.root / "reevaluated/metrics.json")
        self.assertEqual(original["summary"][0]["n_runs"], 2)
        for initial, later in zip(original["runs"], reloaded["runs"]):
            for metric in ("r2", "mae", "rmse"):
                self.assertTrue(np.isfinite(initial[metric]))
                self.assertEqual(initial[metric], later[metric])
            self.assertEqual((initial["n_train"], initial["n_evaluated"]), (4, 4))

    def test_shared_cli_recipe_expands_one_json_to_five_repetitions(self):
        from src.benchmark.yield_prediction import main

        path = generate_random_splits(self.root, {"path": "source.csv"}, 100,
                                      train_percentages=(70,), repeats=5, dataset="toy")[0]
        frame, torch = Mock(), Mock()
        frame.to_string.return_value = "summary"
        torch.cuda.is_available.return_value = False
        def score(run, args, device):
            self.assertEqual((args.epochs, args.train_batch_size, args.batch_size), (50, 128, 128))
            self.assertEqual(device, "cpu")
            return {"model": "reamvp", "run": run["name"], "ratio": "70_30", "split": "test",
                    "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": SimpleNamespace(DataFrame=lambda rows: frame)}), \
             patch("src.benchmark.yield_prediction.evaluate_run", side_effect=score) as evaluator, \
             patch("src.benchmark.yield_prediction.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "reamvp", "--checkpoint", str(self.root), "--split-json", str(path),
                  "--cpu", "--output-dir", str(self.root / "results")])
        self.assertEqual(evaluator.call_count, 5)

    def test_prepared_tokens_geometry_and_all_thirty_index_identities_match(self):
        root = ROOT / "models/reamvp"
        raw = read_graph_archive(root / "data/Buchwald-Hartwig/official_BH_graphs.pt")
        vocab = read_json(root / "pretrained/rnn_geo/vocab.json")
        reactions = [".".join(row[0][:6]) + ">>" + row[0][6] for row in raw[0]]
        tokens, _ = encode_reactions(reactions, vocab)
        self.assertEqual(tokens, [row[1] for row in raw[0]])
        cache = load_graph_cache(root / "data/Buchwald-Hartwig/molecule_graphs.npz")
        original = archive_molecules(raw)
        for name in cache:
            for key in cache[name]:
                np.testing.assert_array_equal(cache[name][key], original[name][key])
        paths = sorted((root / "data/Buchwald-Hartwig").glob("split_*_random_5.json"))
        self.assertEqual(len(paths), 6)
        for path in paths:
            current = read_index_splits(path)
            other = read_index_splits(ROOT / "models/yieldbert/data/Buchwald-Hartwig" / path.name)
            self.assertEqual(len(current), 5)
            for a, b in zip(current, other):
                self.assertEqual(a["identity"], b["identity"])
                self.assertEqual(a["row_indices"], b["row_indices"])
        self.assertEqual(len(resolve_runs(split_json=paths, model="reamvp", checkpoint=self.root)), 30)


if __name__ == "__main__":
    unittest.main()
