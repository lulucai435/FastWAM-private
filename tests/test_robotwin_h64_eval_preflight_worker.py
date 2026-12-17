"""Static/configuration checks, not GPU-render or policy-quality evidence."""
import ast
from pathlib import Path
import re
import subprocess

from hydra import compose, initialize_config_dir
import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/robotwin_h64_eval_preflight_worker.sh"


def test_shell_and_embedded_python_syntax():
    subprocess.run(["bash", "-n", str(WORKER)], check=True)
    blocks = re.findall(r"python - <<'PY'\n(.*?)\nPY", WORKER.read_text(), re.S)
    assert len(blocks) == 2
    for block in blocks:
        ast.parse(block)


def test_worker_bounds_dependencies_and_requires_completed_training():
    text = WORKER.read_text()
    assert "2h bash" in text and "set -euo pipefail" in text
    assert "FINETUNE_STAGE_COMPLETED.json" in text and "step_000100.pt" in text
    assert text.index("verify(os.environ['H64_TRAIN_OUTPUT'], release)") < text.index("python -u -m experiments.robotwin.audit_h64_prior")
    assert "rmbench_eval_deps" in text and "curobo-v0.7.8/src" in text
    assert 'mktemp -d /tmp/fastwam-h64-eval-extensions.' in text
    assert "policy_rollouts=4" in text and "policy_quality_verified=False" in text
    assert "sco " not in text and "--eval_num_episodes" not in text


def test_dispatcher_checks_training_before_create_marker():
    text = (ROOT / "scripts/dispatch_robotwin_h64_preflight.py").read_text()
    assert text.index('wait_for_prerequisite(sco, plan, record, wait=args.wait_for_prerequisite') < text.index('with create_marker.open("x")')
    assert text.index('verify_stage(train_root,') < text.index('with create_marker.open("x")')
    assert 'result["policy_rollouts"] == 4' in text


def test_render_gate_runs_before_expensive_imports_and_weights():
    text = WORKER.read_text()
    assert text.index('export LD_PRELOAD=') < text.index('python scripts/snapshot_refinement_source.py')
    assert '/etc/vulkan/icd.d/nvidia_icd.json' in text
    assert '/usr/share/vulkan/icd.d/nvidia_icd.json' in text
    assert text.index('diagnose_robotwin_render.py') < text.index('verify_robotwin_eval_extras.py')
    assert text.index('diagnose_robotwin_render.py') < text.index('import torch')
    assert 'export PYTHONFAULTHANDLER=1' in text
    assert "assert render['passed'] is True" in text
    assert 'ln -s' not in text and 'apt-get' not in text


@pytest.mark.parametrize("horizon,task", [
    (32, "robotwin_uncond_3cam_384_release_1e-4"),
    (64, "robotwin_uncond_3cam_384_h64_1e-4"),
])
def test_eval_controls_compose(horizon, task):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="sim_robotwin", overrides=[
            f"task={task}", "seed=42", "MULTIRUN.num_gpus=1", "MULTIRUN.max_tasks_per_gpu=1",
            "EVALUATION.task_name=click_alarmclock", "EVALUATION.eval_num_episodes=1",
            "EVALUATION.replan_steps=24", "EVALUATION.num_inference_steps=10",
            "EVALUATION.sigma_shift=5", "EVALUATION.horizon_audit_enabled=true",
            "EVALUATION.instruction_type=unseen", f"EVALUATION.action_horizon={horizon}"])
    assert cfg.EVALUATION.action_horizon == horizon
    assert cfg.EVALUATION.replan_steps == 24 and cfg.EVALUATION.num_inference_steps == 10
    assert cfg.EVALUATION.sigma_shift == cfg.model.action_scheduler.infer_shift == 5
    assert cfg.model.skip_dit_load_from_pretrain and cfg.model.load_text_encoder
    assert cfg.model.action_dit_pretrained_path is None
    assert cfg.mixed_precision == "bf16"
