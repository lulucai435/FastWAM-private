"""One-shot dispatch of the explicitly approved H64 preflight after data readiness.

Waits on the existing download without reserving a GPU. Never retries a create
request, changes the approved resource target, or starts full training/evaluation.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from verify_robotwin_h64_preflight import parse_training_records

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def parse_jobs(output):
    if output.strip() == "No jobs found":
        return []
    jobs = json.loads(output)
    if not isinstance(jobs, list):
        raise ValueError("Unexpected SCO job list response")
    return jobs


def sanitized_cli_error(exc):
    """Keep the server/CLI reason without storing credentials or signed URLs."""
    lines = []
    for line in ((exc.stdout or "") + "\n" + (exc.stderr or "")).splitlines():
        if re.search(r"authorization|access.?key|secret|token|signature|password", line, re.I):
            lines.append("[sensitive diagnostic line omitted]")
        else:
            lines.append(re.sub(r"https?://\S+", "[URL omitted]", line))
    return {"returncode": exc.returncode, "diagnostic": "\n".join(lines)[-8000:]}


def bootstrap_text(plan):
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for key, value in sorted(plan["environment"].items()):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise ValueError("Invalid environment variable name")
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.append("exec " + plan["environment_bootstrap"]["worker_command"])
    return "\n".join(lines) + "\n"


def submitted_environment(plan):
    bootstrap = plan.get("environment_bootstrap")
    if bootstrap is None:
        return plan["environment"]
    path = Path(bootstrap["path"])
    if digest(path) != bootstrap["sha256"] or path.read_text() != bootstrap_text(plan):
        raise ValueError("Environment bootstrap differs from approved plan")
    if plan["command"] != "bash " + shlex.quote(str(path)):
        raise ValueError("Command does not execute approved environment bootstrap")
    # The container runtime needs capabilities before the shell starts. Keep
    # this variable at platform level; long paths are exported by the pinned script.
    return {"NVIDIA_DRIVER_CAPABILITIES": plan["environment"]["NVIDIA_DRIVER_CAPABILITIES"]}


def create_arguments(plan):
    if (plan["workers"], plan["requested_gpus"], plan["automatic_fault_tolerance"]) != (1, 1, False):
        raise ValueError("This dispatcher supports only the reviewed one-GPU finite job")
    args = ["acp", "jobs", "create"]
    for flag, key in (("workspace-name", "workspace"), ("aec2-name", "pool"),
                      ("job-name", "job_name"), ("container-image-url", "image"),
                      ("worker-spec", "worker_spec"), ("worker-nodes", "workers"),
                      ("priority", "priority"), ("quota-type", "quota_type"),
                      ("storage-mount", "storage_mount"), ("command", "command")):
        args.append(f"--{flag}={plan[key]}")
    args.extend(["--training-framework=pytorch", "--enable-fault-tolerance=false"])
    environment = submitted_environment(plan)
    if any(any(char in str(value) for char in (",", ":", "\n")) for value in environment.values()):
        raise ValueError("Unsupported environment value in approved plan")
    # The active ACP runtime requires KEY:VALUE; its bundled help incorrectly
    # advertises KEY=VALUE, which fails before constructing a create request.
    serialized_env = ",".join(f"{key}:{value}" for key, value in environment.items())
    if len(serialized_env.encode("utf-8")) > 1024:
        raise ValueError("ACP custom environment exceeds 1KB; use a pinned bootstrap script")
    args.append("--env=" + serialized_env)
    return args


def dispatch_directory(plan_path, plan):
    # Bind each revision's evidence directory to the approved plan; retain the
    # original default so existing v2 plans remain interpretable.
    name = plan.get("dispatch_directory", "dispatch_v2")
    if not re.fullmatch(r"dispatch_v[1-9][0-9]*(?:_retry[1-9][0-9]*)?", name):
        raise ValueError("Invalid versioned dispatch directory")
    return plan_path.parent / name


def verify_job(job, plan):
    assert job["display_name"] == plan["job_name"]
    assert job["workspace_name"] == plan["workspace"]
    assert job["resource_pool"]["name"] == plan["pool"]
    assert job["scheduling"]["quota_type"].lower() == plan["quota_type"]
    assert job["scheduling"]["priority"] == plan["priority"]
    roles = job["roles"]
    assert len(roles) == 1 and roles[0]["total_replicas"] == 1
    role = roles[0]
    assert role["image_path"] == plan["image"]
    assert role["startup_script"].strip() == plan["command"]
    assert len(role["resource_spec"]) == 1
    spec = role["resource_spec"][0]
    assert spec["name"] == plan["worker_spec"]
    assert int(spec["requests"]["nvidia.com/gpu"]) == 1
    expected_mounts = set()
    for mount in plan["storage_mount"].split(","):
        source, destination = mount.split(":", 1)
        volume, subdir = source.split("/", 1)
        expected_mounts.add(("PV_AFS", volume, "/" + subdir, destination))
    actual_mounts = {(m["type"], m["id"], m["subdir"], m["mount_path"]) for m in job["mount"]}
    assert actual_mounts == expected_mounts
    environment = {item["key"]: item["value"] for item in job["env"]}
    assert all(environment.get(key) == value for key, value in submitted_environment(plan).items())
    return {"name": job["name"], "display_name": job["display_name"], "state": job["state"],
            "workspace": plan["workspace"], "pool": plan["pool"], "verified_target": True,
            "image": plan["image"], "mounts": sorted(actual_mounts), "requested_gpus": 1}


def wait_for_prerequisite(sco, plan, record, *, wait, deadline):
    """Read-only wait; unsuccessful or unknown states never authorize create."""
    while True:
        prerequisite = json.loads(sco([
            "acp", "jobs", "describe", plan["prerequisite_job_id"],
            "--workspace-name", plan["workspace"], "-o", "json"]))
        state = prerequisite["state"]
        if state == "SUCCEEDED":
            return
        if not wait or state not in {"RUNNING", "QUEUEING", "STARTING", "PENDING", "CREATED"}:
            raise RuntimeError(f"Training prerequisite is {state}; no evaluation GPU submission")
        if time.monotonic() >= deadline:
            raise TimeoutError("Training prerequisite wait expired; no evaluation GPU submission")
        record("waiting_for_training_prerequisite", job_id=plan["prerequisite_job_id"],
               job_state=state, gpu_submitted=False)
        time.sleep(min(30, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--download-pid", type=int, required=True)
    parser.add_argument("--wait-hours", type=float, default=24)
    parser.add_argument("--wait-for-prerequisite", action="store_true",
                        help="Wait read-only for the approved evaluation's training dependency")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    approval = json.loads(args.approval.read_text())
    assert approval["approved"] is True
    assert approval["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
    if args.wait_for_prerequisite and plan.get("completion_kind") != "eval_preflight":
        raise ValueError("Prerequisite waiting is only supported for evaluation preflight")
    output = dispatch_directory(args.plan, plan)
    output.mkdir(exist_ok=True)
    lock = (output / "dispatcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    create_marker = output / "CREATE_ATTEMPTED.json"
    if create_marker.exists():
        raise RuntimeError("A create was already attempted. Inspect the exact job; never auto-resubmit.")

    def record(status, **extra):
        payload = dict(status=status, timestamp=datetime.now(timezone.utc).isoformat(), **extra)
        temp = output / "status.pending.json"
        temp.write_text(json.dumps(payload, indent=2) + "\n")
        temp.replace(output / "status.json")
        print(json.dumps(payload), flush=True)

    cluster_env = {key: value for key, value in os.environ.items()
                   if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}

    def sco(arguments, timeout=90):
        return subprocess.run(["/root/.sco/bin/sco", "--profile", plan["profile"], *arguments],
                              env=cluster_env, text=True, capture_output=True, timeout=timeout,
                              check=True).stdout

    def list_matching_jobs():
        result = sco(["acp", "jobs", "list", "--workspace-name", plan["workspace"],
                      "--display-name", plan["job_name"], "--page-size", "100", "-o", "json"])
        return [job for job in parse_jobs(result) if job["display_name"] == plan["job_name"]]

    try:
        assets = ROOT / "data/robotwin_h64_assets"
        manifest_path = assets / "download_manifest.json"
        deadline = time.monotonic() + args.wait_hours * 3600
        download_pid = args.download_pid
        download_child = None
        download_restarts = 0
        while True:
            try:
                manifest = json.loads(manifest_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                manifest = {}
            if manifest.get("status") == "downloads_verified_not_extracted":
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Data readiness wait expired; no GPU submission")
            process_stat = Path(f"/proc/{download_pid}/stat")
            if download_child is not None:
                live = download_child.poll() is None
            else:
                try:
                    live = process_stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
                except FileNotFoundError:
                    live = False
            if not live:
                if download_restarts >= 2:
                    raise RuntimeError("Download exited after two bounded resumptions; no GPU submission")
                # Restart only after authoritative process exit, never because
                # of an observation timeout. HF preserves and resumes fragments.
                download_restarts += 1
                download_env = dict(os.environ, HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_DISABLE_PROGRESS_BARS="1")
                download_child = subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "scripts/prepare_robotwin_h64_assets.py"),
                     "--output", str(assets)], env=download_env, cwd=ROOT,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                download_pid = download_child.pid
                record("resuming_exited_download", download_pid=download_pid,
                       download_restarts=download_restarts, gpu_submitted=False)
            record("waiting_for_verified_dataset", download_pid=download_pid, gpu_submitted=False)
            time.sleep(30)

        record("verifying_and_extracting_dataset", gpu_submitted=False)
        extraction = assets / "dataset_extraction.json"
        if not extraction.exists():
            subprocess.run([sys.executable, str(ROOT / "scripts/extract_robotwin_h64_assets.py"),
                            "--root", str(assets)], check=True)
        data = json.loads(extraction.read_text())
        expected_data = Path(plan["environment"]["FASTWAM_ROBOTWIN_DATA"])
        assert data["status"] == "extracted" and Path(data["dataset"]) == expected_data
        assert (expected_data / "meta/info.json").is_file()
        assert not Path(plan["environment"]["H64_PREFLIGHT_OUTPUT"]).exists()
        archive = Path(plan["environment"]["H64_SOURCE_ARCHIVE"])
        assert digest(archive) == plan["environment"]["H64_SOURCE_SHA256"]
        snapshot = archive.with_suffix("").with_suffix("")
        subprocess.run([sys.executable, str(ROOT / "scripts/snapshot_refinement_source.py"),
                        "--verify", str(snapshot)], check=True)
        for key in ("FASTWAM_ROBOTWIN_STATS", "FASTWAM_ACTION_BACKBONE"):
            assert Path(plan["environment"][key]).is_file(), key
        assert Path(plan["environment"]["DIFFSYNTH_MODEL_BASE_PATH"]).is_dir()
        if plan.get("completion_kind") == "eval_preflight":
            from verify_robotwin_h64_finetune_stage import verify as verify_stage
            wait_for_prerequisite(sco, plan, record, wait=args.wait_for_prerequisite,
                                  deadline=deadline)
            train_root = Path(plan["environment"]["H64_TRAIN_OUTPUT"])
            assert json.loads((train_root / "FINETUNE_STAGE_COMPLETED.json").read_text())["completed"] is True
            verify_stage(train_root, plan["environment"]["FASTWAM_ROBOTWIN_INIT_CHECKPOINT"])
        help_text = sco(["acp", "jobs", "create", "--help"])
        assert all(flag in help_text for flag in ("--storage-mount", "--env", "--worker-spec"))
        usage = sco(["aec2", "clusters", "usage", "--name", plan["pool"]])
        (output / "pool_capacity.txt").write_text(usage)
        if list_matching_jobs():
            raise RuntimeError("The reviewed job name already exists; refusing a duplicate")
        # Current CLI exposes pool totals, not effective member quota. Do not
        # equate them; the single create request must pass platform admission.
        record("submitting_approved_preflight", member_quota_verified=False,
               quota_check="pool_capacity_recorded_platform_admission_required")
        command = create_arguments(plan)
        with create_marker.open("x") as stream:
            json.dump({"plan_sha256": approval["plan_sha256"], "create_attempts": 1,
                       "timestamp": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
        # A timeout is ambiguous. The exception handler stops, leaving the marker
        # intact so a later operator must query before any further create.
        try:
            response = sco(command, timeout=120)
        except subprocess.CalledProcessError as exc:
            failure = sanitized_cli_error(exc)
            (output / "create_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            record("create_command_failed", **failure, automatic_create_retry=False)
            raise
        (output / "create_response.txt").write_text(re.sub(r"https?://\S+", "[URL omitted]", response))
        jobs = []
        for _ in range(6):
            jobs = list_matching_jobs()
            if jobs:
                break
            time.sleep(5)
        assert len(jobs) == 1, "Could not uniquely resolve submitted job; inspect cluster, do not retry create"
        job_id = jobs[0]["name"]
        described = json.loads(sco(["acp", "jobs", "describe", job_id,
                                   "--workspace-name", plan["workspace"], "-o", "json"]))
        # Some SCO describe schemas omit env even when list includes it. Use
        # only observed values from the just-queried exact job, never the plan.
        if "env" not in described and "env" in jobs[0]:
            described["env"] = jobs[0]["env"]
        record("create_acknowledged_verifying_target", job_id=job_id)
        resolved = verify_job(described, plan)
        (output / "submitted_job.json").write_text(json.dumps(resolved, indent=2) + "\n")
        record("submitted_target_verified", **resolved)
        worker_output = Path(plan["environment"]["H64_PREFLIGHT_OUTPUT"])
        monitor_deadline = time.monotonic() + args.wait_hours * 3600
        while True:
            current = json.loads(sco(["acp", "jobs", "describe", job_id,
                                     "--workspace-name", plan["workspace"], "-o", "json"]))
            state = current["state"]
            steps = {}
            for phase in ("train", "resume"):
                path = worker_output / f"{phase}_console.log"
                if path.is_file():
                    steps[phase] = [(str(step), loss) for step, _, loss
                                    in parse_training_records(path.read_text())][-3:]
            record("monitoring_preflight", job_id=job_id, job_state=state, observed_training_steps=steps)
            if state == "SUCCEEDED":
                if plan.get("completion_kind") == "eval_preflight":
                    result = json.loads((worker_output / "EVAL_PREFLIGHT_PASSED.json").read_text())
                    assert result["passed"] is True and result["full_weight_prior_audit_passed"] is True
                    assert result["paired_episode_seeds"] == 2 and result["policy_rollouts"] == 4
                    record("eval_preflight_passed", job_id=job_id, policy_quality_verified=False,
                           results=str(worker_output))
                    break
                if plan.get("completion_kind") == "finetune_stage":
                    result = json.loads((worker_output / "FINETUNE_STAGE_COMPLETED.json").read_text())
                    assert result["completed"] is True and result["training_steps"] == list(range(1, 101))
                    record("finetune_stage_completed", job_id=job_id, full_training_started=True,
                           policy_quality_verified=False, results=str(worker_output))
                    break
                if plan.get("completion_kind") == "batch_capacity":
                    result = json.loads((worker_output / "BATCH_CAPACITY.json").read_text())
                    assert result["completed"] is True and result["gpu_count"] == 1
                    record("batch_capacity_completed", job_id=job_id,
                           largest_tested_passing_batch=result["largest_tested_passing_batch"],
                           smallest_tested_oom_batch=result["smallest_tested_oom_batch"],
                           results=str(worker_output), full_training_started=False)
                    break
                passed = json.loads((worker_output / "PREFLIGHT_PASSED.json").read_text())
                assert passed["passed"] is True
                assert passed["training_steps"] == [1, 2] and passed["resumed_steps"] == [3]
                record("preflight_passed", job_id=job_id, full_training_started=False,
                       observed_training_steps=steps, results=str(worker_output))
                break
            if state in {"FAILED", "SUSPENDED", "DELETED", "DELETING"}:
                raise RuntimeError(f"Preflight {job_id} reached {state}; no automatic resubmission")
            if time.monotonic() >= monitor_deadline:
                raise TimeoutError(f"Monitor window expired for {job_id}; job was not stopped or duplicated")
            time.sleep(30)
    except Exception as exc:
        record("stopped_needs_inspection", error_type=type(exc).__name__,
               error=re.sub(r"https?://\S+", "[URL omitted]", str(exc)),
               create_attempted=create_marker.exists(), automatic_create_retry=False)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
