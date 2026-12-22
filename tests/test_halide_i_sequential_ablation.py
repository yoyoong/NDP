"""Check sequential isolation, checkpoint reuse, and pooled scoring parity."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("halide_i_runner", Path(__file__).with_name("run_halide_i_sequential_ablation.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def base():
    return {"data":{"use_context":False,"context_percentages":[0],"representation":"drfp"},
            "model":{"hidden_dim":256,"num_heads":4,"yield_head":"mlp","layers":3,
                     "target_attention":False,"auxiliary_context":False,"condition_embedding_dim":64,"dropout":0.},
            "diffusion":{"prediction_type":"x0","steps":100,"schedule":"cosine"},
            "training":{"lr":1e-5,"weight_decay":1e-4,"ema_decay":0.,"task_batch_size":1,
                        "terminal_yield_loss_weight":0.},
            "evaluation":{"finetune":False,"sampling_steps":2,"num_samples":32}}


class SequentialAblationTests(unittest.TestCase):
    def test_every_stage_changes_only_its_named_factor(self):
        original = base()
        current = deepcopy(original)
        stages = runner.stages()
        self.assertEqual(stages[0]["key"], "data.representation")
        for stage in stages:
            for value in stage["values"]:
                candidate = runner.change(current, stage["key"], value)
                section, field = stage["key"].split(".")
                restored = deepcopy(candidate)
                restored[section][field] = current[section][field]
                self.assertEqual(restored, current)
            current = runner.change(current, stage["key"], stage["values"][-1])
        self.assertEqual(original, base())
        self.assertEqual(current["data"]["representation"], "role_aware_morgan")
        self.assertFalse(current["evaluation"]["finetune"])

    def test_sampling_trials_reuse_the_same_training_weights(self):
        config = base()
        fitted = runner.fit_job(config,42)
        changed = runner.change(config,"evaluation.sampling_steps",20)
        changed = runner.change(changed,"evaluation.num_samples",64)
        self.assertEqual(runner.fit_job(changed,42), fitted)
        evaluation = runner.evaluation_job(changed,42)
        self.assertEqual(evaluation["kind"], "sample")
        self.assertEqual(evaluation["fit_directory"], fitted["directory"])
        self.assertNotEqual(runner.fit_job(runner.change(config,"model.layers",2),42)["directory"], fitted["directory"])

    def test_context_and_finetuning_cannot_be_enabled(self):
        for key,value in [("data.use_context",True),("data.context_percentages",[0,5]),("evaluation.finetune",True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.change(base(),key,value)

    def test_scoring_matches_canonical_evaluation_with_both_attention_paths(self):
        import torch
        from src.models.model import NeuralDiffusionProcess
        from src.workflow import evaluate
        from src.metrics.regression import point_regression_metrics
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = NeuralDiffusionProcess(
            {"hidden_dim":8,"num_heads":2,"layers":1,"yield_head":"mlp","condition_embedding_dim":4,
             "target_attention":True,"auxiliary_context":True,"dropout":0.},
            {"mode":"yield","prediction_type":"x0","steps":20,"schedule":"cosine"},
            {"validation_context_percentages":[0]}, {"base":2},["base"],0,3,
            min_context=0,evaluation_cfg={"query_batch_size":512}).eval()
        tasks = [{"task_id":str(index),"task_label":str(index),"row_id":torch.arange(n)+index*100,
                  "y":torch.linspace(.1+index*.2,.6+index*.2,n)[:,None],"rxnfp":torch.randn(n,3),
                  "continuous":torch.empty(n,0),"categorical":{"base":torch.arange(n)%2},
                  "condition_labels":[str(i) for i in range(n)]} for index,n in enumerate([7,9])]
        measured = runner.score(model,tasks,steps=2,samples=8,repeats=2,seed=10042,predictions=True)
        predicted,_ = evaluate(model,tasks,{"seed":42,"evaluation":{"sampling_steps":2,"num_samples":8,
            "repeats":2,"sample_batch_size":8,"finetune":False}})
        expected = point_regression_metrics(predicted.true_yield,predicted.prediction_mean)
        self.assertEqual(measured["n_points"],16)
        for key in ["r2","mae","rmse"]:
            self.assertAlmostEqual(measured[key],expected[key]*(100 if key!="r2" else 1),places=10)
        rows = {(row["task_id"],row["row_id"]):row["prediction_mean"] for row in measured["predictions"]}
        for row in predicted.itertuples():
            self.assertAlmostEqual(rows[(row.task_id,row.row_id)],row.prediction_mean,places=10)


if __name__ == "__main__":
    unittest.main()
