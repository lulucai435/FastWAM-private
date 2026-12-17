import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dispatch_robotwin_h64_preflight as dispatch


def run_wait(monkeypatch, states, *, wait=True, deadline=100):
    states = iter(states)
    commands, records = [], []
    monkeypatch.setattr(dispatch.time, "monotonic", lambda: 1)
    monkeypatch.setattr(dispatch.time, "sleep", lambda seconds: None)

    def sco(command):
        commands.append(command)
        return json.dumps({"state": next(states)})

    dispatch.wait_for_prerequisite(
        sco, {"prerequisite_job_id": "pt-test", "workspace": "test-space"},
        lambda status, **data: records.append((status, data)), wait=wait, deadline=deadline)
    return commands, records


def test_wait_is_readonly_and_returns_after_success(monkeypatch):
    commands, records = run_wait(monkeypatch, ["RUNNING", "RUNNING", "SUCCEEDED"])
    assert len(commands) == 3
    assert all(command[:4] == ["acp", "jobs", "describe", "pt-test"] for command in commands)
    assert len(records) == 2
    assert all(not data["gpu_submitted"] for _, data in records)


@pytest.mark.parametrize("state", ["FAILED", "SUSPENDED", "DELETED", "STOPPED", "UNKNOWN"])
def test_abnormal_state_fails_closed(monkeypatch, state):
    with pytest.raises(RuntimeError, match="no evaluation GPU submission"):
        run_wait(monkeypatch, [state])


def test_without_flag_does_not_wait(monkeypatch):
    with pytest.raises(RuntimeError):
        run_wait(monkeypatch, ["RUNNING"], wait=False)


def test_wait_is_bounded(monkeypatch):
    with pytest.raises(TimeoutError):
        run_wait(monkeypatch, ["RUNNING"], deadline=0)
