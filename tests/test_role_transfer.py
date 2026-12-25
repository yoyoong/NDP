"""Synthetic tests for transfer to new molecules and sparse reaction grids."""

from pathlib import Path
import tempfile
import unittest

import torch
import numpy as np
import pandas as pd
import yaml

from src.features.role_transfer import canonical, design, empirical_descriptor, fit_encoder, neighborhoods
from src.models.model import NeuralDiffusionProcess
from src.models.role_transfer import fit_profiles, role_task, select_model, train_model, predict
from scripts.reproduce_role_transfer import grouped, validate
from src.util.artifacts import ROOT


class RoleTransferTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/yield_predict_ood_nested.yaml").read_text())
        self.cfg["training"].update(steps=2, batch_size=4)
        self.cfg["evaluation"].update(num_samples=2, sampling_steps=2)
        self.cfg["model"].update(hidden_dim=16, layers=1)
        self.train = pd.DataFrame({
            "reactants": ["C", "C", "CC", "CC", "CC"],
            "catalyst": ["P", "O", "N", "P", "P"],
            "base": ["CN", "CN", "N", "CN", "CN"],
            "yield": [0.12, 0.32, 0.31, 0.6, 0.8],
        })

    def test_historical_structural_features(self):
        bromide = empirical_descriptor("Brc1ccccn1")
        chloride = empirical_descriptor("Clc1ccccn1")
        self.assertAlmostEqual(bromide[8], 80 / 79.904 * (1 - 0.64))
        np.testing.assert_array_equal(bromide[9:2057], chloride[9:2057])
        self.assertAlmostEqual(np.linalg.norm(bromide[2057:]), 0.15)
        ring = empirical_descriptor("CCOC(=O)c1cnoc1")
        np.testing.assert_allclose(ring[:9], [0, .25, 0, 0, .25, 0, 0, 2.5, 0])
        self.assertAlmostEqual(np.linalg.norm(ring[2057:]), 0.25)
        self.assertEqual(empirical_descriptor("c1ccc2nocc2c1")[7], 1.5)
        self.assertEqual(empirical_descriptor("c1ccc2oncc2c1")[7], 1.)
        self.assertFalse(empirical_descriptor("Clc1ccc(Br)cc1")[:2057].any())

    def test_historical_fixed_parameters_and_extrapolation(self):
        cfg = yaml.safe_load((ROOT / "configs/yield_predict_ood.yaml").read_text())
        data = self.train.copy()
        data["catalyst"] = ["Brc1ccccc1", "Ic1ccccc1", "Brc1ccccc1",
                            "Ic1ccccc1", "Ic1ccccc1"]
        fields = ["reactants", "base"]
        choice = select_model(data, "catalyst", fields, cfg)
        self.assertFalse(choice["scores"])
        self.assertEqual(choice["selected"]["encoder"], "rich")
        # Reduce shrinkage so that the distant chloride requires negative coefficients.
        cfg["model"]["ridge"] = 0.01
        state = fit_profiles(data, "catalyst", fields, cfg["model"])
        query = data.iloc[:1].assign(catalyst="Clc1ccccc1")
        task = role_task(state, query.drop(columns="yield"))
        other = role_task(state, query.assign(**{"yield": [1.]}))
        self.assertNotIn("y", task)
        for key in ["profile", "profile_weight", "rxnfp"]:
            torch.testing.assert_close(task[key], other[key])
        self.assertGreater(task["profile_weight"].item(), 0.)
        self.assertLess(task["profile_weight"].item(), 0.65)
        with self.assertRaisesRegex(ValueError, "selection grid"):
            select_model(data, "catalyst", fields, dict(cfg, selection=self.cfg["selection"]))

    def test_generic_molecular_inputs_and_graph_gradients(self):
        smi = ["O", "CC", "Clc1ccccc1", "Brc1ccccc1", "Cc1ccno1", "C=CC[Pd].P"]
        enc = fit_encoder(self.train, "catalyst", ["reactants", "base"], "graph")
        x = design(smi, enc)
        self.assertEqual(len(np.unique(x, axis=0)), len(smi))
        self.assertEqual(canonical("O.CC"), canonical("CC.O"))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(enc["atom_center"],
                                   np.vstack([neighborhoods(v) for v in enc["vocab"]]).mean(0))
        state = fit_profiles(self.train, "catalyst", ["reactants", "base"], self.cfg["model"])
        task = role_task(state, self.train, training=True)
        model = train_model(task, self.cfg, state)
        self.assertGreater(model.atom_encoder[0].weight.grad.abs().sum().item(), 0)

    def test_inner_selection_is_held_by_canonical_molecule(self):
        train = self.train.copy()
        train.loc[0, "catalyst"] = "CCO"
        train.loc[1, "catalyst"] = "OCC"
        self.cfg["selection"].update(ridge=[0.1], profile_weight=[0., 0.5])
        result = select_model(train, "catalyst", ["reactants", "base"], self.cfg)
        groups = [v for group in result["groups"] for v in group]
        self.assertEqual(sorted(groups), sorted(set(train.catalyst.map(canonical))))
        self.assertEqual(len(result["scores"]), 6)
        best = max(result["scores"], key=lambda s: s["validation_r2"])
        self.assertTrue(all(best[k] == v for k, v in result["selected"].items()))

    def test_split_safety(self):
        frame = pd.DataFrame({"row_id": range(10), "role": list("ABCDE") * 2})
        held = []
        for _, _, _, train, test in grouped(frame, "demo", "role", "demo"):
            self.assertFalse(set(test.role) & set(train.role))
            held.extend(test.row_id.tolist())
        self.assertEqual(sorted(held), list(range(10)))
        with self.assertRaisesRegex(ValueError, "Shared"):
            validate(frame, frame, "role")

    def test_unseen_cells_duplicates_and_unlabeled_inference(self):
        state = fit_profiles(self.train, "catalyst", ["reactants", "base"], self.cfg["model"])
        task = role_task(state, self.train, training=True)
        model = train_model(task, self.cfg, state)
        queries = pd.DataFrame({"reactants": ["CCC", "C"], "base": ["N", "CN"],
                                "catalyst": ["CO", "CCO"]})
        scores = {}
        query = role_task(state, queries, diagnostics=scores)
        self.assertEqual(scores["prior"][0], scores["cell"][0])
        self.assertNotIn("y", query)
        first = predict(model, query, self.cfg)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.ckpt"
            model.save_checkpoint(checkpoint)
            saved = NeuralDiffusionProcess.load_from_checkpoint(checkpoint).eval()
            other = saved.role_task(queries.assign(**{"yield": [1., 0.]}))
            again = predict(saved, other, self.cfg)
        np.testing.assert_array_equal(first, again)
        self.assertTrue(((first >= 0) & (first <= 1)).all())

    def test_blending_uses_target_indices_and_matches_point_estimate(self):
        state = fit_profiles(self.train, "catalyst", ["reactants", "base"], self.cfg["model"])
        model = train_model(role_task(state, self.train, training=True), self.cfg, state)
        query = model.role_task(self.train)
        indices = torch.tensor([3, 0, 2])
        torch.manual_seed(7)
        mixed = model.predict_yield(query, indices, 3, sampling_steps=2)
        weight = query.pop("profile_weight")[indices]
        torch.manual_seed(7)
        raw = model.predict_yield(query, indices, 3, sampling_steps=2)
        expected = (1 - weight) * raw.double().mean(0) + weight * query["profile"][indices]
        torch.testing.assert_close(mixed.mean(0), expected, atol=1e-12, rtol=0)

    def test_role_cannot_be_a_label_or_context_column(self):
        with self.assertRaises(ValueError):
            fit_profiles(self.train, "catalyst", ["yield"], self.cfg["model"])
        with self.assertRaises(ValueError):
            fit_profiles(self.train, "base", ["base"], self.cfg["model"])
