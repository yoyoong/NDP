"""Regression tests for the standalone precursor-only factorial experiment."""
from copy import deepcopy
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

from src.features.ndp_ablation import encode, precursor_morgan, ridge_predictions
from src.util.artifacts import ROOT
from run_ndp_factorial import inner_split, make_model, predict, restrict_linear, solve_blend


class FactorialTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT/"configs/yield_predict.yaml").read_text())
        self.cfg["model"].update(hidden_dim=16, layers=1)
        self.cfg["evaluation"].update(sampling_steps=3, sample_batch_size=3)
        self.settings = dict(n_bits=32, radius=2, count_clip=50, use_chirality=True)
        self.train = pd.DataFrame({"reactants":["CC", "CCO", "N", "CO"]*3,
                                   "base":["C", "CCC"]*6, "yield": np.linspace(.05, .95, 12)})
        self.query = pd.DataFrame({"reactants":["CCCl", "CN"], "base":["O","C"]})

    def test_no_product_or_label_input(self):
        other = self.query.assign(product="not a molecule", row_id=[0, 0], **{"yield":[.3,.5]})
        raw = precursor_morgan(other, ["base"], self.settings)
        self.assertEqual(raw.shape, (2, 198))
        self.assertFalse(raw[:, 64:96].any())
        for svd in [True, False]:
            fit, q, sizes = encode(self.train, self.query, ["base"], self.settings, svd, 2026)
            a, b, d = encode(self.train, other, ["base"], self.settings, svd, 2026)
            self.assertEqual(d, sizes)
            self.assertNotIn("y", q)
            torch.testing.assert_close(fit["rxnfp"], a["rxnfp"])
            torch.testing.assert_close(b["rxnfp"], q["rxnfp"])
            self.assertEqual(sizes["base"], 3)
            # Changing a query molecule cannot change any fitted training feature.
            c, _, _ = encode(self.train, self.query.assign(base="Cl"), ["base"], self.settings, svd, 2026)
            torch.testing.assert_close(fit["rxnfp"], c["rxnfp"])
            np.testing.assert_array_equal(ridge_predictions(fit,q,sizes,[.3])[.3],
                                          ridge_predictions(a,b,d,[.3])[.3])

    def test_onehot_and_embeddings(self):
        for coding in ("onehot","embedding"):
            model = make_model(self.cfg, 32, {"base": 3}, coding)
            e = model.denoiser.embeddings["base"]
            self.assertEqual(e.weight.requires_grad, coding=="embedding")
            if coding=="onehot":
                torch.testing.assert_close(e.weight, torch.eye(3,64))

    def test_zero_column_optimization_and_sampling_parity(self):
        fit, query, sizes = encode(self.train,self.query,["base"],self.settings,False,2026)
        model = make_model(self.cfg, fit["rxnfp"].shape[1], sizes, "embedding")
        original = deepcopy(model)
        small, q, offset = restrict_linear(model,fit,query)
        self.assertLess(small["rxnfp"].shape[1],fit["rxnfp"].shape[1])
        self.assertGreater(float(offset.abs().sum()), 0)
        for net,t in [(model,small),(original,fit)]:
            torch.manual_seed(2026)
            opt = torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=1e-4,fused=True)
            loss = net.loss_for_indices(t,torch.empty(0,dtype=torch.long),torch.arange(12))["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        torch.manual_seed(45)
        ref = original.eval().predict_yield(query,torch.arange(2),6,sampling_steps=3,
                                             sample_batch_size=3).double().mean(0).numpy()
        np.testing.assert_allclose(predict(model,q,offset,self.cfg,6,45),ref,atol=2e-6)

    def test_groups_and_convex_blending(self):
        train, val = inner_split(self.train, "reactants")
        self.assertTrue(set(train.reactants).isdisjoint(val.reactants))
        self.assertEqual(len(train)+len(val),len(self.train))
        a=np.array([.1,.3,.5])
        b=np.array([.6,.6,.7])
        result=solve_blend(.6*a+.4*b,a,{.3:b})
        self.assertAlmostEqual(result["weight"],.4)
        self.assertAlmostEqual(result["blend_r2"],1.)
        self.assertEqual(solve_blend(a,a,{1:a})["weight"],0.)
