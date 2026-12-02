"""AlignReact source fidelity, mapped graphs and shared yield benchmark."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.benchmark.alignreact import (
    ARCHITECTURE, ASSET_FILES, RUNTIME_FILES, VARIANT, build_network, load_condition_pretrained,
    load_graphs, reaction_rows, yield_loss,
)
from src.benchmark.util import (
    YieldData, build_official_reactions, fit_predictor, generate_random_splits, make_predictor,
    read_index_splits, read_json, resolve_runs, sha256, write_json,
)
from src.util.artifacts import ROOT

TINY = {**ARCHITECTURE, "dim": 8, "heads": 2, "local_heads": 1, "n_layer": 1,
        "condition_dim": 8, "condition_layers": 2, "dropout": 0.}


class AlignReactBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = ROOT / "models/alignreact/pretrained/condition_gin"
        if not (cls.prepared / "config.json").exists():
            raise unittest.SkipTest("Run python -m src.benchmark.alignreact prepare first")
        cls.reference = read_json(cls.prepared / "bh_input_reference.json")
        cls.graphs = load_graphs(cls.prepared / "graphs.npz")
        cls.data = ROOT / "models/alignreact/data/Buchwald-Hartwig"
        cls.frame = pd.read_excel(cls.data / "Dreher_and_Doyle_input_data.xlsx", sheet_name="FullCV_01")
        cls.reactions = build_official_reactions(cls.frame, read_json(ROOT / "models/alignreact/source/bh_smiles_reference.json"))

    def setUp(self):
        directory = ROOT / "outputs/validation"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=directory, prefix="alignreact-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assets(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(71)
        model = build_network(**TINY)
        torch.save(model.condition_encoder.gnn.state_dict(), self.root / "condition_gin.pth")
        for name in ASSET_FILES:
            shutil.copyfile(self.prepared / name, self.root / name)
        write_json(self.root / "config.json", {"model": "alignreact", "variant": VARIANT, "revision": "toy",
            "role": "initialization", "architecture": TINY,
            **{name + "_sha256": sha256(self.root / name) for name in (*ASSET_FILES, "condition_gin.pth")}})
        return model

    def test_official_computations_unchanged_and_every_condition_weight_loaded(self):
        import torch

        class StripImports(ast.NodeTransformer):
            def visit_Import(self, node):
                return None
            def visit_ImportFrom(self, node):
                return None
        source = ROOT / "models/alignreact/source"
        for name in RUNTIME_FILES:
            current = StripImports().visit(ast.parse((source / name).read_text()))
            upstream = StripImports().visit(ast.parse((source / "upstream" / name).read_text()))
            self.assertEqual(ast.dump(current), ast.dump(upstream), name)
        state = torch.load(self.prepared / "condition_gin.pth", map_location="cpu", weights_only=True)
        model = build_network()
        report = load_condition_pretrained(model, state)
        self.assertEqual(report["loaded_tensors"], 54)
        for key, value in model.condition_encoder.gnn.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0, msg=key)
        state.pop("gnns.0.mlp.0.weight")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_condition_pretrained(model, state)

    def test_cached_graphs_match_official_atom_mapping_and_condition_graphs(self):
        from models.alignreact.source.utils.Dataset import CNYieldDataset

        observed = reaction_rows(self.reactions, self.reference, self.graphs)
        self.assertEqual(len(observed), 3955)
        self.assertFalse(self.reference["contains_labels"])
        # Check each distinct core and each condition graph against the direct
        # official Dataset, including row order ligand/base/additive/catalyst.
        seen = set()
        for text, row in zip(self.reactions, observed):
            pieces = text.split(">>")[0].split(".")
            aryl, ligand, base, additive = (pieces[i] for i in (0, 3, 4, 5))
            keys = {aryl, ligand, base, additive}
            if keys <= seen:
                continue
            seen |= keys
            core = self.reference["cores"][aryl]
            raw = [self.reference["conditions"][x]["raw_smiles"] for x in (ligand, base, additive)]
            expected = CNYieldDataset([core["mapped_rxn"]], [raw[0]], [self.reference["official_catalyst"]],
                                     [raw[1]], [raw[2]], [0.], condition_type="pretrain")[0]
            for actual_graph, expected_graph in zip(row[:-1], expected[:-1]):
                self.assertEqual(set(actual_graph), set(expected_graph))
                for key in actual_graph:
                    np.testing.assert_array_equal(actual_graph[key], expected_graph[key], err_msg=key)
            retained = row[0]["node_feat"][row[0]["isprod"]]
            np.testing.assert_array_equal(retained[:, 0], row[1]["node_feat"][:, 0])
        self.assertEqual(len(self.reference["cores"]), 15)
        with self.assertRaisesRegex(ValueError, "product"):
            reaction_rows([self.reactions[0].split(">>")[0] + ">>C"], self.reference, self.graphs)

    def test_local_pooling_heads_mask_only_non_reaction_center_atoms(self):
        import torch
        from models.alignreact.source.utils.Dataset import cn_colfn
        from models.alignreact.source.utils.tensor_utils import generate_local_global_mask

        reac, prod, _, _ = cn_colfn(reaction_rows(self.reactions[:2], self.reference, self.graphs))
        mask = generate_local_global_mask(reac, prod, 1, 8, 4)
        self.assertFalse(mask[..., 4:].any())
        local_reac = torch.zeros_like(reac.batch_mask)
        local_reac[reac.batch_mask] = reac.is_rc | ~reac.is_prod
        local_prod = torch.zeros_like(prod.batch_mask)
        local_prod[prod.batch_mask] = prod.is_rc
        expected = ~torch.cat([local_reac, local_prod], dim=1)
        torch.testing.assert_close(mask[:, 0, :, 0], expected)
        self.assertTrue(mask[..., :4].any())
        self.assertTrue((~mask[..., :4]).any())

    def test_soft_labels_and_prediction_use_yield_as_class_zero(self):
        import torch

        label = torch.tensor([0., 25., 100.])
        logits = torch.log(torch.tensor([[.01, .99], [.25, .75], [.99, .01]]))
        expected = sum(float((q * (q.log() - logp))[q > 0].sum()) for q, logp in
                       zip(torch.stack([label, 100.-label], dim=1) / 100., logits)) / 3.
        self.assertAlmostEqual(float(yield_loss(logits, label)), expected, places=6)
        self.assets()
        data = YieldData(self.root / "train.csv", pd.DataFrame(), self.reactions[:3], np.array([0., 25., 100.]), "percent")
        with redirect_stdout(StringIO()):
            predictor = fit_predictor("alignreact", self.root, data, device="cpu", batch_size=3,
                output_dir=self.root / "weights", epochs=1, train_batch_size=3)
        with patch("src.benchmark.alignreact.forward_batch", return_value=logits):
            np.testing.assert_allclose(predictor.predict(self.reactions[:3]), [1., 25., 99.], atol=1e-5)

    def test_training_reloads_portably_and_rejects_wrong_assets_or_split_roles(self):
        import torch

        self.assets()
        data = YieldData(self.root / "train.csv", pd.DataFrame(), self.reactions[:4], np.array([10., 40., 75., 95.]), "percent")
        output = self.root / "weights"
        with redirect_stdout(StringIO()):
            trained = fit_predictor("alignreact", self.root, data, device="cpu", batch_size=2,
                output_dir=output, epochs=2, train_batch_size=3, split_identity="toy")
        training = read_json(output / "benchmark.json")
        self.assertEqual(training["split_identity"], "toy")
        self.assertEqual(training["training"]["learning_rate"], 5e-4)
        self.assertEqual(training["training"]["n_train"], 4)
        self.assertFalse(training["training"]["test_labels_used"])
        original = torch.load(self.root / "condition_gin.pth", weights_only=True)
        self.assertFalse(torch.equal(original["x_embedding1.weight"], trained.model.condition_encoder.gnn.x_embedding1.weight))
        before = trained.predict(self.reactions[:5])
        moved = self.root / "portable"
        shutil.move(output, moved)
        restored = make_predictor("alignreact", moved, None, device="cpu", batch_size=2)
        np.testing.assert_array_equal(before, restored.predict(self.reactions[:5]))
        with self.assertRaises(FileExistsError):
            fit_predictor("alignreact", self.root, data, device="cpu", batch_size=2, output_dir=moved)
        with self.assertRaisesRegex(ValueError, "initialization"):
            fit_predictor("alignreact", moved, data, device="cpu", batch_size=2, output_dir=output)
        with (moved / "bh_input_reference.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            make_predictor("alignreact", moved, None, device="cpu", batch_size=2)

    def test_common_task_trains_and_reevaluates_two_folds(self):
        from src.benchmark.yield_prediction import main

        self.assets()
        pd.DataFrame({"reaction_smiles": self.reactions[:12], "yield": np.arange(12) * 8.}).to_csv(self.root / "data.csv", index=False)
        path = generate_random_splits(self.root, {"path": "data.csv", "format": "csv", "yield_units": "percent",
            "sha256": sha256(self.root / "data.csv")}, 12, train_percentages=(50,), repeats=2, dataset="toy")[0]
        common = ["--model", "alignreact", "--split-json", str(path), "--cpu", "--cpu-threads", "1", "--batch-size", "2"]
        with redirect_stdout(StringIO()):
            main(common + ["--checkpoint", str(self.root), "--epochs", "1", "--train-batch-size", "3",
                 "--checkpoint-dir", str(self.root / "weights"), "--output-dir", str(self.root / "results")])
            main(common + ["--mode", "evaluate", "--checkpoint", str(self.root / "weights/{run}"),
                 "--output-dir", str(self.root / "reload")])
        first, second = (pd.read_csv(self.root / name / "metrics.csv") for name in ("results", "reload"))
        np.testing.assert_array_equal(first[["r2", "mae", "rmse"]], second[["r2", "mae", "rmse"]])
        self.assertEqual(len(first), 2)
        for run in read_index_splits(path):
            metadata = read_json(self.root / "weights" / run["name"] / "benchmark.json")
            self.assertEqual(metadata["split_identity"], run["identity"])

    def test_defaults_expand_all_five_repetitions(self):
        from src.benchmark.yield_prediction import main

        path = generate_random_splits(self.root, {"path": "data.csv"}, 100, train_percentages=(70,), repeats=5, dataset="toy")[0]
        frame, torch = Mock(), Mock()
        frame.to_string.return_value = "summary"
        torch.cuda.is_available.return_value = False
        def score(run, args, device):
            self.assertEqual((args.epochs, args.train_batch_size, args.batch_size), (200, 128, 128))
            return {"model": "alignreact", "run": run["name"], "ratio": "70_30", "split": "test", "r2": .9, "mae": 3., "rmse": 4.}
        with patch.dict(sys.modules, {"torch": torch, "pandas": SimpleNamespace(DataFrame=lambda rows: frame)}), \
             patch("src.benchmark.yield_prediction.evaluate_run", side_effect=score) as evaluator, \
             patch("src.benchmark.yield_prediction.summarize_metrics", return_value=[{"n_runs": 5}]), \
             patch("importlib.metadata.version", return_value="test"), redirect_stdout(StringIO()):
            main(["--model", "alignreact", "--checkpoint", str(self.root), "--split-json", str(path),
                  "--cpu", "--output-dir", str(self.root / "results")])
        self.assertEqual(evaluator.call_count, 5)

    def test_all_thirty_split_identities_match_the_other_models(self):
        paths = sorted(self.data.glob("split_*_random_5.json"))
        self.assertEqual(len(paths), 6)
        for path in paths:
            actual = read_index_splits(path)
            self.assertEqual(len(actual), 5)
            for model in ("yieldbert", "ua_gnn", "t5chem", "reamvp", "hiclr"):
                expected = read_index_splits(ROOT / "models" / model / "data/Buchwald-Hartwig" / path.name)
                for a, b in zip(actual, expected):
                    self.assertEqual(a["identity"], b["identity"])
                    self.assertEqual(a["row_indices"], b["row_indices"])
        self.assertEqual(len(resolve_runs(split_json=paths, model="alignreact", checkpoint=self.prepared)), 30)


if __name__ == "__main__":
    unittest.main()
