"""Resume a frozen campaign and native verification in a detached controller.

python tests/continue_named_splits_ablation.py --output outputs/ablation/NAME --gpus 6 7 --detach
The experiment plan, seeds and completed model files stay unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or not (output / "plan.json").is_file():
        parser.error("Use an existing frozen campaign inside this repository")
    if len(set(args.gpus)) != len(args.gpus) or args.workers_per_gpu < 1:
        parser.error("Use distinct GPU IDs and a positive worker count")
    if args.detach:
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--output", str(output), "--gpus", *args.gpus,
                   "--workers-per-gpu", str(args.workers_per_gpu), "--python", args.python]
        with (output / "controller.log").open("a") as log:
            process = subprocess.Popen(command, cwd="/tmp", stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (output / "controller.pid").write_text(str(process.pid) + "\n")
        print(json.dumps({"controller_pid": process.pid, "output": str(output)}), flush=True)
        return
    with (output / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A controller for this campaign is already running")
        status = {"controller_pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
                  "gpus": args.gpus, "workers_per_gpu": args.workers_per_gpu}
        status_path = output / "controller_status.json"
        def run_child(command, phase, log_name):
            with (output / log_name).open("a") as log:
                process = subprocess.Popen(command, cwd="/tmp", stdout=log, stderr=subprocess.STDOUT)
                write(status_path, {**status, "phase": phase, "child_pid": process.pid})
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
        try:
            summary = read(output / "summary.json") if (output / "summary.json").exists() else {}
            if not summary.get("native_pipeline_confirmed"):
                plan = read(output / "plan.json")
                history = plan.setdefault("resource_history", [])
                history.append({"gpus": plan.get("gpus"), "workers_per_gpu": plan.get("workers_per_gpu", 1),
                                "until_resume_utc": status["started_utc"]})
                plan.update(gpus=args.gpus, workers_per_gpu=args.workers_per_gpu)
                write(output / "plan.json", plan)
                run_child([args.python, "-u", str(ROOT / "tests/run_named_splits_ablation.py"),
                           "--output", str(output), "--gpus", *args.gpus,
                           "--workers-per-gpu", str(args.workers_per_gpu), "--complete-pipeline"],
                          "training", "campaign.log")
                summary = read(output / "summary.json")
                if not summary.get("complete") or not summary.get("native_pipeline_confirmed"):
                    raise RuntimeError("Training exited without complete native sampler confirmation")
            if not (output / "VERIFICATION_DONE.json").exists():
                run_child([args.python, "-u", str(ROOT / "tests/verify_named_splits_ablation.py"),
                           "--output", str(output), "--gpu", args.gpus[0]],
                          "verification", "verification.log")
                write(output / "VERIFICATION_DONE.json", {"complete": True, "completed_at": time.time()})
            write(status_path, {**status, "phase": "complete", "completed_at": time.time()})
            print("CAMPAIGN_AND_VERIFICATION_COMPLETE", flush=True)
        except BaseException as error:
            write(status_path, {**status, "phase": "failed", "error": repr(error), "failed_at": time.time()})
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
