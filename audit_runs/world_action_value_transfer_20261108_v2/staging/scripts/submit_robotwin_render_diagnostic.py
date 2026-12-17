"""Submit a separately approved, hash-pinned render diagnostic version once."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shlex
import sys
import time
from datetime import datetime, timezone

from dispatch_robotwin_h64_preflight import create_arguments, digest, parse_jobs, verify_job, sanitized_cli_error

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit_runs/robotwin_h64"
EXPECTED_PLANS = {
    1: "e3a4210e4ac486a8b6d0ef338018823ab15232e1c325abb4ad44c241cb275e26",
    2: "6da7ff7c6f6123a8307f0064f25d3d7bc2935fd13b5653b4d88a728bf05a8079",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--version", type=int, choices=sorted(EXPECTED_PLANS))
    target.add_argument("--task-setup", action="store_true", help="Submit separately approved task-setup v1")
    args = parser.parse_args()
    expected_plan = ("0d55b849e7615865ae32a39036a63bbab6a7594a1ed6ae8b5585abdb52fc7e74"
                     if args.task_setup else EXPECTED_PLANS[args.version])
    plan_path = AUDIT / ("TASK_SETUP_PLAN_V1.json" if args.task_setup else f"RENDER_DIAGNOSTIC_PLAN_V{args.version}.json")
    approval_path = AUDIT / ("TASK_SETUP_APPROVAL_V1.json" if args.task_setup else f"RENDER_DIAGNOSTIC_APPROVAL_V{args.version}.json")
    approval = json.loads(approval_path.read_text())
    assert digest(plan_path) == approval["plan_sha256"] == expected_plan
    assert approval["submission_approved"] is True
    plan = json.loads(plan_path.read_text())
    assert not Path(plan["output"]).exists()
    source = Path(plan["source"]["path"])
    for path, expected in (
        (Path(plan["robotwin_source"]) / "third_party/RoboTwin/script/test_render.py",
         plan["robotwin_render_self_test_sha256"]),
    ):
        assert digest(path) == expected
    if args.task_setup:
        worker = source / "scripts/robotwin_task_setup_worker.sh"
        assert digest(worker) == plan["source"]["worker_sha256"]
        assert digest(source / "scripts/check_robotwin_task_setup.py") == plan["source"]["task_probe_sha256"]
        assert shlex.split(plan["command"]) == ["bash", str(worker)]
        subprocess.run(["bash", "-n", str(worker)], check=True)
        from verify_robotwin_eval_extras import verify_record
        numpy_spec = plan["numpy_overlay"]
        assert verify_record(numpy_spec["path"], numpy_spec["record_sha256"],
                             record_relative="numpy-1.26.4.dist-info/RECORD") == numpy_spec["hashed_files"]
        verify_record(ROOT / "data/robotwin_h64_assets/runtime_extra_deps_v1",
                      "432af7cddaba98010c3b19641aab752aa6b80827488dccc86ffe8ab52016b6bf")
    elif args.version == 1:
        assert digest(source / "scripts/robotwin_render_diagnostic_worker.sh") == plan["source"]["worker_sha256"]
    else:
        command = shlex.split(plan["command"])
        assert command == ["bash", str(AUDIT / "render_diagnostic_bootstrap_v2.sh")]
        assert digest(command[1]) == plan["bootstrap_sha256"]
        subprocess.run(["bash", "-n", command[1]], check=True)
    if not args.task_setup:
        assert digest(source / "scripts/diagnose_robotwin_render.py") == plan["source"]["diagnostic_sha256"]
    for path, expected in ((source, plan["source"]["content_sha256"]),
                           (Path(plan["robotwin_source"]), plan["robotwin_source_content_sha256"])):
        assert json.loads((path / "SOURCE_MANIFEST.json").read_text())["content_sha256"] == expected
        subprocess.run([sys.executable, str(ROOT / "scripts/snapshot_refinement_source.py"),
                        "--verify", str(path)], check=True)
    output = AUDIT / ("task_setup_dispatch_v1" if args.task_setup else f"render_diagnostic_dispatch_v{args.version}")
    output.mkdir(exist_ok=False)
    env = {k: v for k, v in os.environ.items() if k.lower() not in
           {"http_proxy", "https_proxy", "all_proxy"}}

    def sco(args):
        return subprocess.run(["/root/.sco/bin/sco", "--profile", plan["profile"], *args],
                              env=env, text=True, capture_output=True, timeout=60, check=True).stdout

    def matching():
        return [job for job in parse_jobs(sco([
            "acp", "jobs", "list", "--workspace-name", plan["workspace"],
            "--display-name", plan["job_name"], "--page-size", "100", "-o", "json"]))
                if job["display_name"] == plan["job_name"]]

    def record(**data):
        data.update(timestamp=datetime.now(timezone.utc).isoformat(),
                    automatic_create_retry=False, plan_sha256=expected_plan)
        (output / "status.json").write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data), flush=True)

    try:
        help_text = sco(["acp", "jobs", "create", "--help"])
        assert all(flag in help_text for flag in ("--env", "--storage-mount", "--enable-fault-tolerance"))
        (output / "create_help.txt").write_text(help_text)
        (output / "pool_capacity.txt").write_text(sco(["aec2", "clusters", "usage", "--name", plan["pool"]]))
        assert not matching(), "Duplicate job exists; do not create"
        command = create_arguments(plan)
        with (output / "CREATE_ATTEMPTED.json").open("x") as stream:
            json.dump({"plan_sha256": expected_plan, "command": command}, stream, indent=2)
        record(status="creating", create_attempted=True)
        # Exactly one call. If uncertain, inspect by name; never repeat create.
        response = sco(command)
        (output / "create_response.txt").write_text(response)
        jobs = []
        for _ in range(6):
            jobs = matching()
            if jobs:
                break
            time.sleep(2)
        assert len(jobs) == 1, "Cannot uniquely resolve created job; inspect without resubmitting"
        job_id = jobs[0]["name"]
        record(status="created_pending_verification", job_id=job_id)
        job = json.loads(sco(["acp", "jobs", "describe", job_id,
                              "--workspace-name", plan["workspace"], "-o", "json"]))
        if "env" not in job:
            job["env"] = jobs[0]["env"]
        verified = verify_job(job, plan)
        spec = job["roles"][0]["resource_spec"][0]["requests"]
        record(status="submitted_verified", job_id=job_id, job=verified,
               resource_requests=spec, worker_timeout_seconds=plan["worker_timeout_seconds"])
    except subprocess.CalledProcessError as exc:
        record(status="stopped_needs_inspection", error=sanitized_cli_error(exc))
        raise SystemExit(1)
    except Exception as exc:
        record(status="stopped_needs_inspection", error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == "__main__":
    main()
