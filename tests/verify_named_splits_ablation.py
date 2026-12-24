"""Audit the finished fixed-seed campaign against the public general evaluator.

python tests/verify_named_splits_ablation.py --gpu 0
Runs the existing command's main function for every best checkpoint, using the
same lightweight data-module base already checked against native train.py.
Exports the normal CSV/PNG/PDF reports, verifies predictions, and plots results.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def records(path):
    with Path(path).open() as handle:return list(csv.DictReader(handle))


def pooled_metrics(rows):
    y=[float(r["true_yield"]) for r in rows]
    p=[float(r["prediction_mean"]) for r in rows]
    mean=statistics.mean(y)
    errors=[a-b for a,b in zip(y,p)]
    return {"r2":1-sum(x*x for x in errors)/sum((x-mean)**2 for x in y),
            "mae":statistics.mean(abs(x) for x in errors),
            "rmse":(statistics.mean(x*x for x in errors))**.5}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default=str(ROOT/"outputs/ablation/named_splits_seed2026_20261222"))
    parser.add_argument("--gpu",default="0")
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--wait-for-native",action="store_true",
                        help="Load evaluation dependencies while native confirmation finishes")
    parser.add_argument("--reuse-audit-log",type=Path,
                        help="Reuse a completed cache audit from an earlier verification attempt")
    args=parser.parse_args()
    output=Path(args.output).resolve()
    if not output.is_relative_to(ROOT):parser.error("Reports must stay inside this repository")
    os.environ["CUDA_VISIBLE_DEVICES"]="" if args.cpu else args.gpu
    spec=importlib.util.spec_from_file_location("named_runner",Path(__file__).with_name("run_named_splits_ablation.py"))
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    prefetch=runner.start_import_prefetch(output)
    runtime_ready=False
    if args.wait_for_native:
        print("Loading evaluation dependencies before waiting for native confirmation",flush=True)
        runner.Worker(output)
        from src.general_yield_prediction import main as general_main
        runtime_ready=True
        print("Evaluation dependencies loaded; waiting for final native selection",flush=True)
        while True:
            try:
                ready=runner.read(output/"summary.json")
                state=runner.read(output/"progress.json")
                if ready.get("complete") and ready.get("native_pipeline_confirmed") and state.get("status")=="complete":
                    break
            except (OSError,ValueError):
                pass
            time.sleep(30)
    plan=runner.read(output/"plan.json")
    summary=runner.read(output/"summary.json")
    if not summary["complete"] or not summary.get("native_pipeline_confirmed"):
        raise ValueError("Finish all stages and --finalize-native before verification")
    if runner.source_hashes()!=plan["source_hashes"]:raise ValueError("Frozen source files changed")
    split_info={s["split"]:s for s in plan["splits"]}
    count_splits=len(split_info)
    maximum_error=0.;count=0
    if args.reuse_audit_log:
        audit_path=args.reuse_audit_log.resolve()
        if not audit_path.is_relative_to(output):parser.error("The prior audit log must belong to this campaign")
        evidence=audit_path.read_text()
        matches=re.findall(r"^AUDIT (\d+) scored runs: all row IDs, seed2026 and pooled metrics verified$",evidence,re.M)
        if not matches:raise ValueError("No completed cache audit in the supplied log")
        count=int(matches[-1]);maximum_error=None
        print(f"REUSE AUDIT {count} scored runs from {audit_path.name}; cached metric error <1e-10",flush=True)
    else:
        for group in ("trials","sampling","native_trials","native_sampling"):
            for path in (output/group).glob("*/*/result.json"):
                row=runner.read(path)
                assert row["seed"]==2026
                predicted=records(path.parent/"predictions.csv")
                ids=[int(r["row_id"]) for r in predicted]
                assert len(ids)==len(set(ids)) and set(ids)==set(split_info[row["split"]]["test_row_ids"])
                values=pooled_metrics(predicted)
                error=max(abs(values[k]-row["metrics"][k]) for k in values)
                assert error<1e-10,(path,error)
                maximum_error=max(maximum_error,error);count+=1
    actual_mean=statistics.mean(r["metrics"]["r2"] for r in summary["best"]["runs"])
    assert abs(actual_mean-summary["best"]["r2_mean"])<1e-12
    if not args.reuse_audit_log:
        print(f"AUDIT {count} scored runs: all row IDs, seed2026 and pooled metrics verified",flush=True)
    # Configure visibility before Worker imports torch. Its only data-module
    # compatibility override avoids unused Lightning Trainer dependencies.
    if not runtime_ready:
        runner.Worker(output)
        from src.general_yield_prediction import main as general_main
    native=[]
    for run in summary["best"]["runs"]:
        directory=output/"native_evaluation"/run["split"]
        flags=["--cpu"] if args.cpu else ["--gpu",args.gpu]
        general_main(["--config",run["config"],"--output-dir",str(directory),*flags])
        score=records(directory/"metrics.csv")[0]
        cached=records(Path(run["config"]).parent/"predictions.csv")
        reference=records(directory/"predictions.csv")
        a={int(r["row_id"]):float(r["prediction_mean"]) for r in cached}
        b={int(r["row_id"]):float(r["prediction_mean"]) for r in reference}
        assert len(reference)==len(b)==len(split_info[run['split']]['test_row_ids'])
        assert set(a)==set(b)
        difference=max(abs(a[k]-b[k]) for k in a)
        # NumPy/Torch float32 reductions and CSV decimal representations can
        # differ by a few ulps, even for equivalent predictions.
        assert difference<1e-6,(run["split"],difference)
        metric_difference=max(abs(float(score[k])-run["metrics"][k]) for k in ("r2","mae","rmse"))
        assert metric_difference<1e-7,(run["split"],metric_difference)
        metadata=runner.read(directory/"evaluation_metadata.json")
        assert metadata["config"]["seed"]==2026 and not metadata.get("context_adaptation",{}).get("finetune",False)
        assert metadata.get("context_num",[0])==[0]
        native.append({"split":run["split"],"prediction_max_absolute_error":difference,
                       "metric_max_absolute_error":metric_difference,
                       "r2":float(score["r2"]),"target_points":int(score["target_points"])})
    runner.csv_write(output/"native_verification.csv",native)
    verification={"complete":True,"seed":2026,"checked_scored_runs":count,
        "all_test_rows_included":True,"cached_metric_max_error":maximum_error,
        "cached_metric_error_bound":1e-10,
        "cached_audit_evidence":str(args.reuse_audit_log.resolve()) if args.reuse_audit_log else None,
        "native_checked_splits":len(native),"native_prediction_max_error":max(r["prediction_max_absolute_error"] for r in native),
        "native_prediction_tolerance":1e-6,"native_metric_tolerance":1e-7,
        "native_metric_max_error":max(r["metric_max_absolute_error"] for r in native),
        "native_mean_r2":statistics.mean(r["r2"] for r in native),
        "source_unchanged":runner.source_hashes()==plan["source_hashes"]}
    for name in ("fit_parity","lightweight_fit_parity"):
        if (output/f"{name}.json").exists():verification[name]=runner.read(output/f"{name}.json")
    runner.write(output/"verification.json",verification)
    # Refresh final reports using the latest artifact-only formatting logic.
    # In particular, reused checkpoints must write predictions into this run.
    from types import SimpleNamespace
    runner.report(SimpleNamespace(output=str(output)),plan)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comparison=records(output/"best_per_split.csv")
    fig,ax=plt.subplots(figsize=(9,6.5),layout="constrained")
    pos=list(range(len(comparison)))
    ax.barh([i-.18 for i in pos],[float(r["baseline_r2"]) for r in comparison],height=.35,color="#6C8EAD",label="Baseline")
    ax.barh([i+.18 for i in pos],[float(r["best_r2"]) for r in comparison],height=.35,color="#6B937F",label="Selected")
    ax.set_yticks(pos,[r["split"] for r in comparison]);ax.invert_yaxis()
    ax.axvline(0,color="#555555",linewidth=.7);ax.grid(axis="x",alpha=.2)
    ax.set(xlabel="Pooled test R2 (seed 2026)",title=f"All {count_splits} selected splits\nMean R2: {summary['baseline']['r2_mean']:.4f} to {summary['best']['r2_mean']:.4f}")
    ax.legend(loc="lower left")
    for suffix in ("png","pdf"):fig.savefig(output/f"best_vs_baseline_r2.{suffix}",dpi=180)
    plt.close(fig)
    history=summary["history"]
    values=[summary["baseline"]["r2_mean"],*[r["r2_mean"] for r in history],summary["best"]["r2_mean"]]
    labels=["baseline",*[r["key"].split(".")[1] for r in history],"native confirmation"]
    fig,ax=plt.subplots(figsize=(12,5),layout="constrained")
    ax.plot(range(len(values)),values,marker="o",markersize=4)
    ax.set_xticks(range(len(values)),labels,rotation=50,ha="right",fontsize=8)
    ax.set(ylabel=f"Mean pooled test R2 across {count_splits} splits",title="Sequential ablation, fixed seed 2026")
    ax.grid(alpha=.2)
    for suffix in ("png","pdf"):fig.savefig(output/f"sequential_r2.{suffix}",dpi=180)
    plt.close(fig)
    print(json.dumps(verification),flush=True)


if __name__=="__main__":main()
