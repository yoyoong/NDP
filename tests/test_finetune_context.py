"""Exercise count/percentage configuration and real, temporary head adaptation."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.data.context import configured_context, context_levels, context_size
from src.data.dataset import resolve_dataset_config
from src.metrics.regression import point_regression_metrics
from src.models.model import NeuralDiffusionProcess
from src.workflow import build_model, evaluate, evaluate_task, validation


def task(n=10, name="first"):
    return {"task_id":name,"task_label":name,"row_id":torch.arange(n),
            "y":torch.linspace(.1,.8,n)[:,None],"rxnfp":torch.randn(n,4),
            "continuous":torch.empty(n,0),"categorical":{"base":torch.arange(n)%2},
            "condition_labels":[str(i) for i in range(n)]}


def model_config():
    return {"data":{"split_method":"ood","use_context":True,"context_type":"count",
                    "context_num":[1,3],"categorical_conditions":["base"],"min_context":0},
            "model":{"hidden_dim":8,"num_heads":2,"layers":1,"condition_embedding_dim":4,
                     "yield_head":"mlp","target_attention":False,"auxiliary_context":False},
            "diffusion":{"mode":"yield","steps":20,"schedule":"cosine","prediction_type":"x0"},
            "training":{"validation_context_num":[1,3],"max_context_points":8,
                        "max_target_points":16,"validation_seed":10007,
                        "validation_samples":2,"validation_draws":2},
            "evaluation":{"query_batch_size":32,"sampling_steps":2,"num_samples":2,"repeats":2,
                          "finetune":False},"seed":7}


def make_model(config=None):
    c=model_config() if config is None else config
    return NeuralDiffusionProcess(c["model"],c["diffusion"],c["training"],{"base":2},["base"],0,4,
        context_type=c["data"]["context_type"],context_num=c["data"]["context_num"],
        min_context=0,evaluation_cfg=c["evaluation"]).eval()


class FinetuneContextTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_units_validation_and_percentage_rounding(self):
        for kind, values in [("count",[1.2]),("count",[True]),("count",[-1]),
                             ("count",[1,1]),("count",[]),("count",[float("inf")]),
                             ("percentages",[float("nan")]),("percentages",[100]),("other",[1])]:
            with self.subTest(kind=kind,values=values),self.assertRaises(ValueError):
                context_levels(kind,values)
        with self.assertRaisesRegex(ValueError,"positive"):
            context_levels("count",[0,1],positive=True)
        self.assertEqual(context_levels("count",[1.,3.]),[1,3])
        self.assertEqual(context_size(100,2.5,"percentages"),2)
        self.assertEqual(context_size(20,.01,"percentages",0),1)
        self.assertEqual(context_size(10,3,"count",8),3)

    def test_normalization_preserves_finetune_sizes_when_pretraining_has_no_context(self):
        base={"data":{"dataset":"buchwald_hartwig_neves","split_method":"ood",
                      "ood_type":"reactants","ood_tag":"fixture","ood_values":{"test":["Brc1ccccc1"]},
                      "use_context":False,"context_type":"count","context_num":[1,3]}}
        normalized=resolve_dataset_config(base)
        self.assertEqual(normalized["data"]["context_num"],[1,3])
        self.assertEqual(normalized["training"]["validation_context_num"],[0])
        self.assertNotIn("context_percentages",normalized["data"])
        legacy=deepcopy(base)
        legacy["data"].update(use_context=True,context_percentages=[0,25])
        legacy["data"].pop("context_type")
        legacy["data"].pop("context_num")
        legacy["training"]={"validation_context_percentages":[5,10]}
        normalized=resolve_dataset_config(legacy)
        self.assertEqual(configured_context(normalized),("percentages",[0.,25.]))
        self.assertEqual(configured_context(normalized,validation=True),("percentages",[5.,10.]))
        self.assertNotIn("validation_context_percentages",normalized["training"])

    def test_omitted_context_settings_disable_context_for_ood_training(self):
        raw={"seed":7,"data":{"dataset":"buchwald_hartwig_neves","split_method":"ood",
             "ood_type":"reactants","ood_tag":"fixture","ood_values":{"test":["Brc1ccccc1"]}}}
        normalized=resolve_dataset_config(raw)
        self.assertFalse(normalized["data"]["use_context"])
        self.assertEqual(normalized["data"]["min_context"],0)
        self.assertEqual(normalized["data"]["context_num"],[0])
        self.assertEqual(normalized["training"]["validation_context_num"],[0])
        self.assertEqual(configured_context(resolve_dataset_config(normalized)),("percentages",[0.]))
        self.assertEqual(normalized["data"]["task_batch_size"],1)
        raw["training"]={"task_batch_size":3}
        self.assertEqual(resolve_dataset_config(raw)["data"]["task_batch_size"],3)
        raw["data"]["task_batch_size"]=2
        self.assertEqual(resolve_dataset_config(raw)["data"]["task_batch_size"],2)
        c=model_config()
        c["data"],c["training"]=normalized["data"],normalized["training"]
        c["data"]["categorical_conditions"]=["base"]
        data=SimpleNamespace(vocab_sizes={"base":2},continuous_dim=0,feature_dim=4,feature_metadata=None,
            vocabs={"base":{"a":0,"b":1}},continuous_stats={},continuous_columns=[],tasks={"train":[task()]})
        model=build_model(c,data)
        self.assertEqual(model.context_num,[0])
        self.assertEqual(model.validation_context_num,[0])
        with patch.object(model,"loss_for_indices",return_value={"loss":torch.tensor(0.)}) as loss:
            model.training_task_loss(data.tasks["train"][0])
        self.assertEqual(len(loss.call_args.args[1]),0)
        self.assertEqual(set(loss.call_args.args[2].tolist()),set(range(10)))

    def test_explicit_context_settings_keep_legacy_ood_opt_in(self):
        base={"data":{"dataset":"buchwald_hartwig_neves","split_method":"ood",
              "ood_type":"reactants","ood_tag":"fixture","ood_values":{"test":["Brc1ccccc1"]}}}
        for settings,expected in [({"context_type":"count","context_num":[1,3]},("count",[1,3])),
                                  ({"context_percentages":[0,25]},("percentages",[0.,25.])),
                                  ({"context_ratios":[0,.25]},("percentages",[0.,25.])),
                                  ({"use_context":True},("percentages",[0.,5.,10.,20.]))]:
            with self.subTest(settings=settings):
                raw=deepcopy(base)
                raw["data"].update(settings)
                normalized=resolve_dataset_config(raw)
                self.assertTrue(normalized["data"]["use_context"])
                self.assertEqual(configured_context(normalized),expected)
                self.assertEqual(configured_context(normalized,validation=True),expected)

    def test_build_model_wires_count_episodes_and_keeps_pretraining_control(self):
        c=model_config()
        data=SimpleNamespace(vocab_sizes={"base":2},continuous_dim=0,feature_dim=4,feature_metadata=None,
            vocabs={"base":{"a":0,"b":1}},continuous_stats={},continuous_columns=[],tasks={"train":[task()]})
        model=build_model(c,data)
        self.assertEqual(model.context_num,[1,3])
        model.context_num=[3]
        with patch.object(model,"loss_for_indices",return_value={"loss":torch.tensor(0.)}) as loss:
            model.training_task_loss(data.tasks["train"][0])
        _,observed,targets=loss.call_args.args
        self.assertEqual(len(observed),3)
        self.assertEqual(len(targets),7)
        self.assertFalse(set(observed.tolist())&set(targets.tolist()))
        c["data"]["use_context"]=False
        self.assertEqual(build_model(c,data).context_num,[0])
        self.assertEqual(c["data"]["context_num"],[1,3])

    def test_real_finetuning_never_changes_original_or_reads_target_labels(self):
        model=make_model()
        original=task()
        weights={name:p.clone() for name,p in model.state_dict().items()}
        rng=torch.get_rng_state().clone()
        options=dict(repeats=1,num_samples=2,sampling_steps=2,eta=0,seed=17,context_type="count",
                     finetune=True,finetune_steps=2,finetune_lr=.01,finetune_prior_strength=0.,
                     finetune_objective="denoising")
        measured=evaluate_task(model,original,[1,3],**options)
        changed={**original,"y":original["y"].clone()}
        targets=measured[0]["target_indices"]
        changed["y"][targets]=1-changed["y"][targets]
        repeated=evaluate_task(model,changed,[1,3],**options)
        for first,second in zip(measured,repeated):
            np.testing.assert_array_equal(first["samples"],second["samples"])
            self.assertTrue(first["finetune_applied"])
        self.assertEqual([r["context_size"] for r in measured],[1,3])
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,weights[name],rtol=0,atol=0)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_plain_prediction_matches_sampling_and_never_uses_adaptation_or_target_yields(self):
        model=make_model()
        original=task()
        targets=torch.arange(10)
        weights={name:value.clone() for name,value in model.state_dict().items()}
        torch.manual_seed(2026)
        expected=model.sample_task(original,torch.empty(0,dtype=torch.long),targets,
                                   num_samples=3,sampling_steps=2,sample_batch_size=2)
        model.hparams["evaluation_cfg"].update(finetune=True,finetune_steps=-1,finetune_lr="invalid")
        changed={**original,"y":1-original["y"]}
        with patch.object(model,"context",side_effect=AssertionError("Context encoded")), patch(
            "src.models.model.finetune_options",side_effect=AssertionError("adaptation settings parsed")
        ), patch("src.models.model.adapt_yield_head",side_effect=AssertionError("head adapted")):
            torch.manual_seed(2026)
            actual=model.predict_yield(changed,targets,num_samples=3,sampling_steps=2,sample_batch_size=2)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,weights[name],rtol=0,atol=0)
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_training_validation_pools_count_levels_across_task_sizes(self):
        c=model_config()
        model=make_model(c)
        tasks=[task(),task(12,"second")]
        predictions,_=evaluate(model,tasks,c)
        expected=np.mean([point_regression_metrics(group.true_yield,group.prediction_mean)["r2"]
                          for _,group in predictions.groupby("context_num")])
        self.assertAlmostEqual(validation(model,tasks,c),expected)

    def test_new_and_historical_checkpoints_restore_their_context_semantics(self):
        model=make_model()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"new.ckpt"
            model.save_checkpoint(path)
            restored=NeuralDiffusionProcess.load_from_checkpoint(path)
            self.assertEqual((restored.context_type,restored.context_num),("count",[1,3]))
            state=torch.load(path,weights_only=False)
            state["hyper_parameters"].pop("context_type")
            state["hyper_parameters"].pop("context_num")
            state["hyper_parameters"]["context_ratios"]=[0.,.25]
            state["hyper_parameters"]["training_cfg"]={"validation_context_percentages":[0,25]}
            torch.save(state,path)
            historical=NeuralDiffusionProcess.load_from_checkpoint(path)
            self.assertEqual((historical.context_type,historical.context_num),("percentages",[0.,25.]))
            self.assertEqual(historical.validation_context_num,[0.,25.])


if __name__=="__main__":
    unittest.main()
