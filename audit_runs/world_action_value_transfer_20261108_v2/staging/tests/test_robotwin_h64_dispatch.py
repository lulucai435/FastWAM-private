"""Offline safety checks; these tests never contact SCO or allocate resources."""
import copy
import json
from pathlib import Path
import sys
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dispatch_robotwin_h64_preflight import create_arguments, dispatch_directory, parse_jobs, sanitized_cli_error, verify_job


def test_cli_failure_preserves_reason_without_secrets():
    failure = subprocess.CalledProcessError(70, ["sco"], output="Error: quota exceeded",
                                          stderr="Authorization: private\nhttps://host/path?signature=private\nrequest failed")
    result = sanitized_cli_error(failure)
    assert result["returncode"] == 70
    assert "quota exceeded" in result["diagnostic"]
    assert "request failed" in result["diagnostic"]
    assert "private" not in result["diagnostic"]


def test_versioned_dispatch_evidence():
    path = Path("audit/plan.json")
    assert dispatch_directory(path, {}) == Path("audit/dispatch_v2")
    assert dispatch_directory(path, {"dispatch_directory": "dispatch_v3"}) == Path("audit/dispatch_v3")
    assert dispatch_directory(path, {"dispatch_directory": "dispatch_v3_retry1"}) == Path("audit/dispatch_v3_retry1")
    for name in ("../dispatch_v2", "/tmp/dispatch_v3", "dispatch_v3/child", ""):
        with pytest.raises(ValueError):
            dispatch_directory(path, {"dispatch_directory": name})


@pytest.fixture
def plan():
    return dict(workspace="workspace", pool="pool", job_name="h64-preflight", profile="loop",
                workers=1, requested_gpus=1, automatic_fault_tolerance=False,
                worker_spec="one-gpu", image="registry/image:pinned", priority="NORMAL",
                quota_type="reserved", storage_mount="volume/user:/data,volume/shared:/share",
                command="bash /data/frozen/worker.sh", environment={"SOURCE": "/data/source.tar.gz"})


def test_exact_finite_command(plan):
    args = create_arguments(plan)
    assert args[:3] == ["acp", "jobs", "create"]
    assert "--worker-nodes=1" in args
    assert "--enable-fault-tolerance=false" in args
    assert "--command=bash /data/frozen/worker.sh" in args
    assert "--env=SOURCE:/data/source.tar.gz" in args
    assert "--wait" not in args  # no indefinite create RPC or accidental retry


@pytest.mark.parametrize("field,value", [("workers", 2), ("requested_gpus", 8),
                                         ("automatic_fault_tolerance", True)])
def test_reject_scope_expansion(plan, field, value):
    plan[field] = value
    with pytest.raises(ValueError, match="reviewed one-GPU"):
        create_arguments(plan)


def test_job_list_no_results_is_not_json():
    assert parse_jobs("No jobs found\n") == []
    assert parse_jobs("[]") == []
    with pytest.raises(ValueError):
        parse_jobs("")  # an empty/error response must not mean no duplicates


def test_resolved_job_mount_and_resource_verification(plan):
    job = dict(name="pt-test", display_name="h64-preflight", workspace_name="workspace",
               resource_pool={"name": "pool"}, state="QUEUEING",
               scheduling={"quota_type": "RESERVED", "priority": "NORMAL"},
               roles=[dict(total_replicas=1, image_path="registry/image:pinned",
                           startup_script=plan["command"],
                           resource_spec=[dict(name="one-gpu", requests={"nvidia.com/gpu": "1"})])],
               mount=[dict(type="PV_AFS", id="volume", subdir="/user", mount_path="/data"),
                      dict(type="PV_AFS", id="volume", subdir="/shared", mount_path="/share")],
               env=[dict(key="SOURCE", value="/data/source.tar.gz")])
    assert verify_job(job, plan)["verified_target"]
    wrong = copy.deepcopy(job)
    wrong["mount"][0]["subdir"] = "/"
    with pytest.raises(AssertionError):
        verify_job(wrong, plan)
    wrong = copy.deepcopy(job)
    wrong["roles"][0]["resource_spec"][0]["requests"]["nvidia.com/gpu"] = "8"
    with pytest.raises(AssertionError):
        verify_job(wrong, plan)
