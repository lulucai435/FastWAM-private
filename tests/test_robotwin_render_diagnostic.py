from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_robotwin_render import ENV_KEYS, passed, run_logged, diagnose


def test_success_keeps_log(tmp_path):
    log = tmp_path / "test.log"
    assert run_logged([sys.executable, "-c", "print('hello')"], log) == {
        "returncode": 0, "timed_out": False}
    assert log.read_text().strip() == "hello"


def test_original_zero_exit_is_not_enough():
    status = {"returncode": 0, "timed_out": False}
    assert not passed("original", status, "Render Error\nchild_completed:original")
    assert not passed("original", status, "Render Well")
    assert passed("original", status, "Render Well\nchild_completed:original")


@pytest.mark.parametrize("code", [-11, 1, 139])
def test_native_failure_is_not_pass(code):
    assert not passed("cuda", {"returncode": code, "timed_out": False}, "child_completed:cuda")


def test_timeout_recorded(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
    monkeypatch.setattr(subprocess, "run", timeout)
    assert run_logged(["unused"], tmp_path / "timeout.log") == {
        "returncode": None, "timed_out": True}


def test_refuses_log_overwrite(tmp_path):
    log = tmp_path / "existing.log"
    log.write_text("keep")
    with pytest.raises(FileExistsError):
        run_logged(["unused"], log)
    assert log.read_text() == "keep"


def test_refuses_output_reuse(tmp_path):
    root = tmp_path / "robotwin"
    (root / "script").mkdir(parents=True)
    (root / "script/test_render.py").write_text("pass")
    with pytest.raises(FileExistsError):
        diagnose(root, tmp_path)


def test_environment_inventory_allowlist():
    assert not any(key in ENV_KEYS for key in ("AWS_SECRET_ACCESS_KEY", "SCO_TOKEN", "HTTP_PROXY"))
