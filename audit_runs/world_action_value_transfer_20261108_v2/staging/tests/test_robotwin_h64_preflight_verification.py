"""Regression checks for Rich-rendered logs and fail-closed artifact verification."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_robotwin_h64_preflight import parse_training_records, verify
from dispatch_robotwin_h64_preflight import parse_training_records as monitor_parser


@pytest.mark.parametrize("line", [
    "[train] epoch=0 step=1/2 loss=0.7637 loss_action=0.5",
    "09/26 [15:18:14] INFO | >>  epoch=0 step=1/2 loss=0.7637 trainer.py:738",
    "\x1b[32mepoch=0 step=1/2 loss=0.7637\x1b[0m",
    "epoch=0\n  step=1/2\n loss=0.7637",
])
def test_rendered_and_plain_training_logs(line):
    assert parse_training_records(line) == [(1, 2, "0.7637")]
    assert monitor_parser is parse_training_records


@pytest.fixture
def artifacts(tmp_path):
    def write(name, text):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    write("runtime.json", '{"gpu_name":"test"}')
    write("hardware.csv", "index, name\n0, test\n")
    write("data_validation.json", '{"passed":true}')
    write("train_console.log", "INFO | >> epoch=0 step=1/2 loss=0.7637\n"
          "INFO | >> epoch=0 step=2/2 loss=12.6942\n")
    write("resume_console.log", "DeepSpeed Model and Optimizer accelerator.py:3809\n"
          " loaded from input dir\nRestored dataloader progress: trainer.py:637\n"
          "epoch=0 batch_in_epoch=2 sample_offset=2\n"
          "INFO | >> epoch=0 step=3/3 loss=2.3839\n")
    for phase, step in (("train", 2), ("resume", 3)):
        state = f"{phase}/checkpoints/state/step_{step:06d}"
        write(f"{state}/trainer_state.json", json.dumps({"global_step": step}))
        for path in (f"{phase}/checkpoints/weights/step_{step:06d}.pt",
                     f"{state}/scheduler.bin", f"{state}/random_states_0.pkl",
                     f"{state}/pytorch_model/mp_rank_00_model_states.pt",
                     f"{state}/pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"):
            write(path, "nonempty fixture")
    return tmp_path


def test_success_does_not_write_or_modify_worker_artifacts(artifacts):
    result = verify(artifacts)
    assert result["passed"] and not result["exact_scale_preflight_passed"]
    assert result["results"]["resume"]["losses"] == [2.3839]
    assert not (artifacts / "PREFLIGHT_PASSED.json").exists()
    assert "microbatch-1" not in result["scope"]
    assert "batch configuration not validated" in result["scope"]


@pytest.mark.parametrize("log", [
    "", "epoch=0 step=1/2 loss=1\n",
    "epoch=0 step=1/2 loss=1\nepoch=0 step=1/2 loss=1\nepoch=0 step=2/2 loss=1",
    "epoch=0 step=1/2 loss=nan\nepoch=0 step=2/2 loss=1",
    "epoch=0 step=1/2 loss=1\nepoch=0 step=2/2 loss=inf",
    "epoch=0 step=1/2 loss=invalid\nepoch=0 step=2/2 loss=1",
    "epoch=0 step=1/3 loss=1\nepoch=0 step=2/3 loss=1",
])
def test_reject_bad_step_or_loss_records(artifacts, log):
    (artifacts / "train_console.log").write_text(log)
    with pytest.raises(ValueError):
        verify(artifacts)


@pytest.mark.parametrize("damage", ["empty_optimizer", "wrong_step", "failed_data", "no_full_resume"])
def test_reject_incomplete_evidence(artifacts, damage):
    if damage == "empty_optimizer":
        next((artifacts / "resume").rglob("*optim_states.pt")).write_text("")
    elif damage == "wrong_step":
        next((artifacts / "resume").rglob("trainer_state.json")).write_text('{"global_step":2}')
    elif damage == "failed_data":
        (artifacts / "data_validation.json").write_text('{"passed":false}')
    else:
        (artifacts / "resume_console.log").write_text("epoch=0 step=3/3 loss=2.3839")
    with pytest.raises(ValueError):
        verify(artifacts)


def test_posthoc_cli_preserves_failed_job_and_refuses_overwrite(artifacts):
    output = artifacts / "revalidated.json"
    command = [sys.executable, str(ROOT / "scripts/verify_robotwin_h64_preflight.py"),
               "--root", str(artifacts), "--output", str(output), "--posthoc-job-id", "pt-test"]
    subprocess.run(command, check=True, capture_output=True)
    report = json.loads(output.read_text())
    assert report["original_platform_state"] == "FAILED"
    assert not report["gpu_rerun"] and not report["platform_state_changed"]
    assert not (artifacts / "PREFLIGHT_PASSED.json").exists()
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_worker_uses_shared_verifier():
    script = (ROOT / "scripts/robotwin_h64_preflight_worker.sh").read_text()
    assert 'python scripts/verify_robotwin_h64_preflight.py --root "${H64_PREFLIGHT_OUTPUT}"' in script
    assert "re.findall" not in script
