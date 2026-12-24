"""Check fixed seeds, sequential isolation, weight reuse and native score parity."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
import unittest

spec=importlib.util.spec_from_file_location("named_ablation",Path(__file__).with_name("run_named_splits_ablation.py"))
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def base():
    return {"seed":2026,"data":{"representation":"drfp","use_context":False,"context_num":[0]},
            "model":{"num_heads":4,"hidden_dim":256},
            "diffusion":{},
            "training":{"seed":2026,"validation_seed":2026},
            "evaluation":{"finetune":False,"sampling_steps":20,"num_samples":32}}


class NamedAblationTests(unittest.TestCase):
    def test_each_candidate_changes_one_field_and_never_the_seed(self):
        c=base()
        for stage in runner.stages():
            section,field=stage["key"].split(".")
            for value in stage["values"]:
                candidate=runner.change(c,stage["key"],value)
                candidate[section].pop(field,None)
                expected=deepcopy(c)
                expected[section].pop(field,None)
                self.assertEqual(candidate,expected)
        self.assertEqual(c,base())
        for key in ("training.seed","training.validation_seed"):
            with self.assertRaises(ValueError):runner.change(c,key,42)

    def test_sampling_ablations_reuse_exact_training_configs(self):
        c=base();plan={"base":c};split={"split":"Halide_I"}
        changed=runner.change(runner.change(c,"evaluation.sampling_steps",5),"evaluation.num_samples",64)
        fitted=runner.job_for(c,split,plan)
        sampling=runner.job_for(changed,split,plan)
        self.assertEqual(sampling["fit_directory"],fitted["directory"])
        self.assertEqual(runner.job_for(changed,split,plan,fitting=True),fitted)
        self.assertNotEqual(runner.job_for(runner.change(c,"model.hidden_dim",128),split,plan),fitted)

    def test_native_confirmation_preserves_monitor_but_reuses_sample_count_weights(self):
        c=base();plan={"base":c};split={"split":"Halide_I"}
        changed=runner.change(c,"evaluation.sampling_steps",5)
        fitted=runner.native_job(changed,split,plan,fitting=True)
        self.assertEqual(fitted["config"]["evaluation"]["sampling_steps"],5)
        self.assertNotEqual(fitted["directory"],runner.job_for(c,split,plan)["directory"])
        sampled=runner.native_job(runner.change(changed,"evaluation.num_samples",64),split,plan)
        self.assertEqual(sampled["fit_directory"],fitted["directory"])
        self.assertEqual(runner.native_job(c,split,plan),runner.job_for(c,split,plan))

    def test_every_split_has_equal_weight(self):
        for count in (10,13):
            c=base();plan={"base":c,"splits":[{"split":f"split{i}"} for i in range(count)]}
            with self.subTest(count=count),tempfile.TemporaryDirectory() as directory:
                for i,split in enumerate(plan["splits"]):
                    job=runner.job_for(c,split,plan)
                    runner.write(Path(directory)/job["directory"]/"result.json",{
                        "split":split["split"],"metrics":{"r2":i/20-.2,"mae":i/100,"rmse":i/90,
                                                           "target_points":100*(i+1)}})
                measured=runner.summarize(c,plan,directory)
                self.assertEqual(measured["n_splits"],count)
                self.assertEqual(measured["expected_splits"],count)
                self.assertAlmostEqual(measured["r2_mean"],statistics.mean(i/20-.2 for i in range(count)))

    def test_exclusion_is_exact_and_retains_plate2_new(self):
        names=["Halide_Br","Halide_Cl","Nonpyridyl","Plate2","Plate2_new"]
        kept,removed=runner.selected_splits([{"split":name} for name in names],["Halide Cl","Nonpyridyl","Plate2"])
        self.assertEqual([row["split"] for row in kept],["Halide_Br","Plate2_new"])
        self.assertEqual(removed,["Halide_Cl","Nonpyridyl","Plate2"])
        with self.assertRaises(ValueError):runner.selected_splits([{"split":"A"}],["unknown"])

    def test_reuse_allows_template_edit_but_rejects_executable_changes(self):
        prior={"source_config":str(runner.ROOT/"configs/yield_predict.yaml"),
               "source_hashes":{"src/workflow.py":"original","configs/yield_predict.yaml":"before"}}
        self.assertEqual(runner.validate_reuse_sources(prior,{"src/workflow.py":"original","configs/yield_predict.yaml":"after"}),
                         ["configs/yield_predict.yaml"])
        with self.assertRaises(ValueError):
            runner.validate_reuse_sources(prior,{"src/workflow.py":"changed","configs/yield_predict.yaml":"before"})

    def test_reuse_links_only_identical_jobs_without_excluded_failure(self):
        c=base();split={"split":"Halide_I","test_row_ids":[3,4]};plan={"base":c}
        job=runner.job_for(c,split,plan)
        with tempfile.TemporaryDirectory() as before,tempfile.TemporaryDirectory() as after:
            path=Path(before)/job["directory"]
            runner.write(path/"result.json",{"identity":runner.digest(job),"seed":2026,"metrics":{"target_points":2}})
            runner.write(Path(before)/"invalid_profiles"/job["profile"]/"Halide_Cl.json",{"identity":"excluded"})
            self.assertTrue(runner.reuse_job(after,job,before))
            self.assertTrue((Path(after)/job["directory"]).is_symlink())
            self.assertFalse(runner.job_failures(after,job))
            self.assertFalse(runner.reuse_job(after,job,before))
            bad=deepcopy(job);bad["config"]["model"]["hidden_dim"]=128
            with tempfile.TemporaryDirectory() as other:
                with self.assertRaises(ValueError):runner.reuse_job(other,bad,before)

    def test_failed_configuration_never_uses_a_successful_subset_mean(self):
        c=base();plan={"base":c,"splits":[{"split":f"split{i}"} for i in range(13)]}
        with tempfile.TemporaryDirectory() as directory:
            completed=runner.job_for(c,plan["splits"][0],plan)
            runner.write(Path(directory)/completed["directory"]/"result.json",{
                "split":"split0","metrics":{"r2":.99,"mae":.01,"rmse":.02}})
            failed=runner.job_for(c,plan["splits"][1],plan)
            runner.record_failure(directory,failed,"Nonfinite training loss")
            measured=runner.summarize(c,plan,directory)
            self.assertEqual(measured["status"],"failed")
            self.assertEqual(measured["n_splits"],1)
            self.assertIsNone(measured["r2_mean"])
            self.assertEqual(measured["failed_splits"],["split1"])
            self.assertLess(runner.rank_score(measured),runner.rank_score({"r2_mean":-10}))

    def test_failed_sampler_does_not_invalidate_its_finite_training_weights(self):
        c=base();plan={"base":c};split={"split":"Halide_I"}
        fit=runner.job_for(c,split,plan)
        sample=runner.job_for(runner.change(c,"evaluation.num_samples",64),split,plan)
        with tempfile.TemporaryDirectory() as directory:
            runner.record_failure(directory,sample,"Nonfinite diffusion samples")
            self.assertFalse(runner.job_failures(directory,fit))
            self.assertTrue(runner.job_failures(directory,sample))

    def test_fast_scoring_matches_native_across_query_batches(self):
        import torch
        from src.models.model import NeuralDiffusionProcess
        from src.workflow import evaluate
        from src.metrics.regression import point_regression_metrics
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model=NeuralDiffusionProcess(
            {"hidden_dim":8,"num_heads":2,"layers":1,"condition_embedding_dim":4,"yield_head":"mlp",
             "target_attention":True,"auxiliary_context":True},
            {"mode":"yield","steps":20,"schedule":"cosine","prediction_type":"v"},
            {"validation_context_num":[0]},{"base":2},["base"],0,3,min_context=0,
            context_type="count",context_num=[0],evaluation_cfg={"query_batch_size":5}).eval()
        tasks=[{"task_id":str(i),"task_label":str(i),"row_id":torch.arange(n)+i*100,
                "y":torch.linspace(.1,.8,n)[:,None],"rxnfp":torch.randn(n,3),
                "continuous":torch.empty(n,0),"categorical":{"base":torch.arange(n)%2},
                "condition_labels":[str(x) for x in range(n)]} for i,n in enumerate([7,9])]
        actual=runner.score(model,tasks,steps=2,samples=8,repeats=2,seed=12026,predictions=True)
        state={key:value.clone() for key,value in model.state_dict().items()}
        uncached=runner.score(model,tasks,steps=2,samples=8,repeats=2,seed=12026,
                              predictions=True,cache_features=False)
        self.assertEqual(actual["predictions"],uncached["predictions"])
        self.assertGreater(actual["reaction_projection_cache"]["hits"],0)
        self.assertNotIn("forward",model.denoiser.core.__dict__)
        for key,value in model.state_dict().items():self.assertTrue(torch.equal(value,state[key]))
        with torch.no_grad(),runner.reaction_projection_cache(model) as stats:
            value=torch.randn(1,3,3)
            model.denoiser.core(value)
            model.denoiser.core(value)
            value[...,0].add_(1)
            model.denoiser.core(value)
        self.assertEqual(stats,{"calls":3,"computations":2,"hits":1})
        native,_=evaluate(model,tasks,{"seed":2026,"evaluation":{"sampling_steps":2,"num_samples":8,
            "sample_batch_size":8,"repeats":2,"finetune":False}})
        expected=point_regression_metrics(native.true_yield,native.prediction_mean)
        for key in ("r2","mae","rmse"):self.assertAlmostEqual(actual[key],expected[key],places=10)
        self.assertEqual(actual["target_points"],16)
        points={(r["task_id"],r["row_id"]):r["prediction_mean"] for r in actual["predictions"]}
        for row in native.itertuples():
            self.assertAlmostEqual(points[(row.task_id,row.row_id)],row.prediction_mean,places=10)


if __name__=="__main__":unittest.main()
