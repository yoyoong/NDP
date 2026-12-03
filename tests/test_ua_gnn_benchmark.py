"""UA-GNN numerical compatibility, calibration and shared task integration."""
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from benchmark.models.ua_gnn.yield_prediction import (
    ARCHITECTURE, build_network, graph_bank, load_graph_cache, reaction_molecules,
)
from benchmark.util import (
    YieldData, fit_predictor, generate_random_splits, load_index_data, make_predictor, read_index_splits,
    read_json, resolve_runs, sha256, write_json,
)
from src.util.artifacts import ROOT


def toy_catalog():
    rng = np.random.default_rng(3)
    result = {}
    for name, count in [("C", 1), ("CC", 2), ("CO", 3)]:
        src = np.r_[np.arange(count - 1), np.arange(1, count)]
        dst = np.r_[np.arange(1, count), np.arange(count - 1)]
        result[name] = {"node_attr": rng.integers(0, 2, (count, 43)).astype(bool),
                        "edge_attr": rng.integers(0, 2, (len(src), 8)).astype(bool),
                        "src": src, "dst": dst}
    return result


class UAGNNBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / "outputs/validation"
        directory.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=directory, prefix="ua-gnn-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def assets(self):
        catalog = toy_catalog()
        values = list(catalog.values())
        cache = self.root / "molecules.npz"
        np.savez_compressed(cache, smiles=np.asarray(list(catalog)),
            node_ptr=np.r_[0, np.cumsum([len(g["node_attr"]) for g in values])],
            edge_ptr=np.r_[0, np.cumsum([len(g["edge_attr"]) for g in values])],
            **{key: np.concatenate([g[key] for g in values]) for key in values[0]})
        write_json(self.root / "config.json", {"version": 1, "model": "ua_gnn",
            "graph_cache": "molecules.npz", "graph_cache_sha256": sha256(cache), "mc_dropout_passes": 30,
            "architecture": {**ARCHITECTURE, "hidden_feats": 8, "readout_feats": 16, "predict_hidden_feats": 12}})
        return cache

    def test_training_reload_mc_dropout_and_population_label_calibration(self):
        import torch

        torch.set_num_threads(1)
        cache = self.assets()
        self.assertEqual(set(load_graph_cache(cache)), {"C", "CC", "CO"})
        reactions = ["C.CC>>CO", "CC.C>>CO", "C.C.CC>>CO", "CC>>CO"]
        labels = np.array([10., 30., 80., 100.])
        train = YieldData(self.root / "train.csv", pd.DataFrame(), reactions, labels, "percent")
        output = self.root / "trained"
        predictor = fit_predictor("ua_gnn", self.root, train, device="cpu", batch_size=2,
                                  output_dir=output, epochs=2, train_batch_size=3, split_identity="toy-split")
        metadata = read_json(output / "benchmark.json")
        self.assertEqual(metadata["split_identity"], "toy-split")
        self.assertEqual(metadata["label_transform"]["std_ddof"], 0)
        self.assertAlmostEqual(predictor.std, labels.std(ddof=0))
        self.assertEqual((metadata["training"]["n_seen_per_epoch"], metadata["training"]["n_train"]), (3, 4))
        self.assertEqual(metadata["training"]["milestones"], [400, 450])
        self.assertEqual(metadata["training"]["selection"], "final_fixed_epoch")
        state = torch.random.get_rng_state().clone()
        first = predictor.predict(reactions)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(first.shape, (4,))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, predictor.predict(reactions))
        loaded = make_predictor("ua_gnn", output, None, device="cpu", batch_size=2)
        np.testing.assert_array_equal(first, loaded.predict(reactions))
        self.assertTrue(all(module.training for module in loaded.model.modules() if isinstance(module, torch.nn.Dropout)))
        self.assertFalse(loaded.model.mpnn.training)
        with self.assertRaisesRegex(ValueError, "does not contain"):
            loaded.predict(["N>>CO"])
        with self.assertRaises(FileExistsError):
            fit_predictor("ua_gnn", self.root, train, device="cpu", batch_size=2, output_dir=output)
        with self.assertRaisesRegex(ValueError, "starts from scratch"):
            fit_predictor("ua_gnn", output, train, device="cpu", batch_size=2, output_dir=self.root / "other")
        with (output / "molecule_graphs.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            make_predictor("ua_gnn", output, None, device="cpu", batch_size=2)

    def test_multiplicity_permutation_and_missing_components(self):
        import torch

        torch.manual_seed(1)
        model = build_network(hidden_feats=8, readout_feats=16, predict_hidden_feats=12).eval()
        catalog = toy_catalog()
        texts = ["C.CC.C>>CO", "CC.C.C>>CO", "CC.C>>CO"]
        bank, reactants, products = graph_bank(catalog, texts, "cpu")
        self.assertEqual(bank["n_graphs"], 3)
        with torch.no_grad():
            features = model.reaction_features(model.mpnn(bank), reactants, products)
        torch.testing.assert_close(features[0], features[1])
        self.assertFalse(torch.allclose(features[0], features[2]))
        self.assertEqual(reaction_molecules("C~C>CC>CO"), (["C-C", "CC"], ["CO"]))
        with self.assertRaisesRegex(ValueError, "exactly one product"):
            reaction_molecules("C>>C.CO")

    @unittest.skipUnless(importlib.util.find_spec("dgl"), "Optional DGL reference is needed for upstream parity")
    def test_outputs_and_all_parameter_gradients_match_official_dgl_model(self):
        import dgl
        import torch

        # Upstream is an unchanged standalone script using a bare util import.
        spec = importlib.util.spec_from_file_location("ua_gnn_upstream_reference", ROOT / "benchmark/models/ua_gnn/source/model.py")
        upstream = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"util": SimpleNamespace(MC_dropout=lambda model: None)}):
            spec.loader.exec_module(upstream)
        reference = upstream.reactionMPNN(43, 8).double().eval()
        actual = build_network().double().eval()
        actual.load_state_dict(reference.state_dict(), strict=True)
        catalog = toy_catalog()
        texts = ["C.CC.C>>CO", "CC.C>>CO"]
        def molecule(name):
            values = catalog[name] if name is not None else {
                "src": np.array([], dtype=int), "dst": np.array([], dtype=int),
                "node_attr": np.empty((0, 43)), "edge_attr": np.empty((0, 8))}
            graph = dgl.graph((values["src"], values["dst"]), num_nodes=len(values["node_attr"]))
            graph.ndata["attr"] = torch.tensor(values["node_attr"], dtype=torch.float64)
            graph.edata["edge_attr"] = torch.tensor(values["edge_attr"], dtype=torch.float64)
            return graph
        parts = [reaction_molecules(text) for text in texts]
        rmols = [dgl.batch([molecule(r[i] if i < len(r) else None) for r, _ in parts]) for i in range(3)]
        pmols = [dgl.batch([molecule(p[0]) for _, p in parts])]
        expected = reference(rmols, pmols)
        bank, reactants, products = graph_bank(catalog, texts, "cpu")
        bank = {key: value.double() if key in {"node_attr", "edge_attr"} else value for key, value in bank.items()}
        observed = actual(bank, reactants, products)
        for a, b in zip(observed, expected):
            torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-9)
        sum(x.square().sum() for x in observed).backward()
        sum(x.square().sum() for x in expected).backward()
        expected_params = dict(reference.named_parameters())
        for name, parameter in actual.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(parameter.grad, expected_params[name].grad, rtol=1e-5, atol=1e-8, msg=name)

    def test_shared_cli_uses_ua_gnn_recipe_and_expands_all_five_repetitions(self):
        from benchmark.yield_prediction_benchmark import main

        path = generate_random_splits(self.root, {"path": "source.csv"}, 100,
                                      train_percentages=(70,), repeats=5, dataset="toy")[0]
        frame = Mock()
        frame.to_string.return_value = "summary"
        torch = Mock()
        torch.cuda.is_available.return_value = False
        def score(run, args, device):
            self.assertEqual((args.epochs, args.train_batch_size, args.batch_size), (500, 128, 128))
            self.assertEqual(device, "cpu")
            return {"model": "ua_gnn", "run": run["name"], "ratio": "70_30", "split": "test",
                    "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": SimpleNamespace(DataFrame=lambda rows: frame)}), \
             patch("benchmark.yield_prediction_benchmark.evaluate_run", side_effect=score) as evaluator, \
             patch("benchmark.yield_prediction_benchmark.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "ua_gnn", "--checkpoint", str(self.root), "--split-json", str(path),
                  "--cpu", "--output-dir", str(self.root / "results")])
        self.assertEqual(evaluator.call_count, 5)
        self.assertEqual(len(read_json(self.root / "results/metrics.json")["runs"]), 5)

    def test_prepared_bh_feature_catalog_covers_the_shared_dataset(self):
        data = ROOT / "benchmark/data/Buchwald-Hartwig_Ahneman"
        if not (data / "split_70_30_random_5.json").is_file():
            self.skipTest("Run python -m benchmark.models.ua_gnn.yield_prediction prepare first")
        _, stages = load_index_data(data / "split_70_30_random_5.json", run_name="70_30_Random1")
        model_root = ROOT / "benchmark/models/ua_gnn"
        config = read_json(model_root / "config.json")
        cache = model_root / config["graph_cache"]
        self.assertEqual(sha256(cache), config["graph_cache_sha256"])
        catalog = load_graph_cache(cache)
        for stage in ("train", "test"):
            for text in stages[stage].reactions:
                reactants, products = reaction_molecules(text)
                self.assertTrue(set(reactants + products) <= set(catalog))
        self.assertEqual(len(resolve_runs(split_json=list(data.glob("split_*_random_5.json")),
                                         model="ua_gnn", checkpoint=model_root)), 30)


if __name__ == "__main__":
    unittest.main()
