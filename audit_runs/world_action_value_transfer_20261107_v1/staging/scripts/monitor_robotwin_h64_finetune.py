"""Bounded, read-only monitoring of an already-submitted H64 fine-tuning job.

Never creates, copies, stops, resumes, or otherwise mutates an ACP job.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time

from dispatch_robotwin_h64_preflight import parse_jobs, verify_job
from verify_robotwin_h64_preflight import parse_training_records
from verify_robotwin_h64_finetune_stage import verify


def training_progress(root):
    log = Path(root) / "train_console.log"
    records = parse_training_records(log.read_text()) if log.is_file() else []
    steps = [step for step, _, _ in records]
    if steps != list(range(1, len(steps) + 1)):
        raise ValueError("Non-contiguous or duplicate training records")
    if any(total != 100 or step > 100 or not math.isfinite(float(loss))
           for step, total, loss in records):
        raise ValueError("Unexpected step budget or nonfinite loss")
    return {"last_step": steps[-1] if steps else 0,
            "recent_steps": [{"step": step, "loss": float(loss)} for step, _, loss in records[-3:]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=8)
    args = parser.parse_args()
    if not 0 < args.hours <= 24:
        parser.error("Monitoring window must be positive and at most24 hours")
    plan = json.loads(args.plan.read_text())
    assert plan["completion_kind"] == "finetune_stage"
    submitted = json.loads((args.plan.parent / plan["dispatch_directory"] / "submitted_job.json").read_text())
    assert submitted["name"] == args.job_id and submitted["verified_target"] is True
    args.output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    def sco(arguments):
        return subprocess.run(["/root/.sco/bin/sco", "--profile", plan["profile"], *arguments],
                              env=env, text=True, capture_output=True, check=True, timeout=45).stdout
    def record(status, **extra):
        payload = dict(status=status, job_id=args.job_id,
                       timestamp=datetime.now(timezone.utc).isoformat(), **extra)
        pending = args.output / "status.pending.json"
        pending.write_text(json.dumps(payload, indent=2) + "\n")
        pending.replace(args.output / "status.json")
        print(json.dumps(payload), flush=True)
    root = Path(plan["environment"]["H64_PREFLIGHT_OUTPUT"])
    deadline = time.monotonic() + args.hours * 3600
    verified = False
    while time.monotonic() < deadline:
        try:
            job = json.loads(sco(["acp", "jobs", "describe", args.job_id,
                                  "--workspace-name", plan["workspace"], "-o", "json"]))
            if not verified:
                if "env" not in job:
                    jobs = parse_jobs(sco(["acp", "jobs", "list", "--workspace-name", plan["workspace"],
                                           "--display-name", plan["job_name"], "--page-size", "100", "-o", "json"]))
                    exact = [item for item in jobs if item["name"] == args.job_id]
                    assert len(exact) == 1
                    job["env"] = exact[0]["env"]
                verify_job(job, plan)
                verified = True
            assert job["name"] == args.job_id and job["display_name"] == plan["job_name"]
            progress = training_progress(root)
            state = job["state"]
            record("monitoring_existing_job", job_state=state, **progress)
            if state == "SUCCEEDED":
                marker = json.loads((root / "FINETUNE_STAGE_COMPLETED.json").read_text())
                assert marker["completed"] is True
                result = verify(root, plan["environment"]["FASTWAM_ROBOTWIN_INIT_CHECKPOINT"])
                (args.output / "verified_stage.json").write_text(json.dumps(result, indent=2) + "\n")
                record("finetune_stage_verified", job_state=state, **progress, policy_quality_verified=False)
                return
            if state in {"FAILED", "SUSPENDED", "DELETED", "DELETING"}:
                record("terminal_needs_inspection", job_state=state, **progress, automatic_resubmission=False)
                return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            # A read timeout is not a terminal job state. Requery the same ID.
            record("query_unavailable_retrying_same_job", automatic_resubmission=False)
        except Exception as exc:
            record("evidence_needs_inspection", error_type=type(exc).__name__, automatic_resubmission=False)
            raise
        time.sleep(30)
    record("monitor_window_expired", job_stopped=False, automatic_resubmission=False)


if __name__ == "__main__":
    main()
