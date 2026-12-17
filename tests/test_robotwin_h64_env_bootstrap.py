import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dispatch_robotwin_h64_preflight import bootstrap_text, create_arguments, submitted_environment


def fixture_plan(tmp_path):
    plan = json.loads((ROOT / "audit_runs/robotwin_h64/EVAL_PREFLIGHT_PLAN_V1.json").read_text())
    plan["environment_bootstrap"] = {"path": str(tmp_path / "bootstrap.sh"),
                                     "worker_command": plan["command"]}
    plan["command"] = "bash " + plan["environment_bootstrap"]["path"]
    content = bootstrap_text(plan)
    Path(plan["environment_bootstrap"]["path"]).write_text(content)
    plan["environment_bootstrap"]["sha256"] = hashlib.sha256(content.encode()).hexdigest()
    return plan


def test_old_oversized_env_fails_before_create():
    plan = json.loads((ROOT / "audit_runs/robotwin_h64/EVAL_PREFLIGHT_PLAN_V1.json").read_text())
    with pytest.raises(ValueError, match="1KB"):
        create_arguments(plan)


def test_bootstrap_preserves_runtime_and_small_platform_env(tmp_path):
    plan = fixture_plan(tmp_path)
    args = create_arguments(plan)
    assert "--env=NVIDIA_DRIVER_CAPABILITIES:all" in args
    subprocess.run(["bash", "-n", plan["environment_bootstrap"]["path"]], check=True)
    assert "export H64_TRAIN_OUTPUT=" in bootstrap_text(plan)


@pytest.mark.parametrize("mutation", ["file", "plan", "command"])
def test_bootstrap_tampering_rejected(tmp_path, mutation):
    plan = fixture_plan(tmp_path)
    if mutation == "file":
        Path(plan["environment_bootstrap"]["path"]).write_text("exit 0\n")
    elif mutation == "plan":
        plan["environment"]["H64_TRAIN_OUTPUT"] = "/wrong"
    else:
        plan["command"] = "bash /wrong.sh"
    with pytest.raises(ValueError):
        submitted_environment(plan)


def test_shell_values_are_literal(tmp_path):
    plan = fixture_plan(tmp_path)
    plan["environment"] = {"TEST_VALUE": "hello ' $USER `false`", "NVIDIA_DRIVER_CAPABILITIES": "all"}
    plan["environment_bootstrap"]["worker_command"] = "python -c 'import os; print(os.environ[\"TEST_VALUE\"])'"
    script = bootstrap_text(plan)
    result = subprocess.run(["bash"], input=script, text=True, capture_output=True, check=True)
    assert result.stdout.strip() == plan["environment"]["TEST_VALUE"]
