"""Exercise evaluation orchestration with fake subprocesses, never a GPU/simulator."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.robotwin import eval_robotwin_single as single
from experiments.robotwin import run_robotwin_manager as manager


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "disposable_source"
    robotwin = source / "third_party/RoboTwin"
    robotwin.mkdir(parents=True)
    (source / "experiments/robotwin/fastwam_policy").mkdir(parents=True)
    entry = source / "experiments/robotwin/eval_robotwin_single.py"
    entry.touch()
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_text("fake checkpoint; not loaded")
    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    monkeypatch.setattr(single, "PROJECT_ROOT", source)
    monkeypatch.setattr(manager, "PROJECT_ROOT", source)
    monkeypatch.setattr(manager, "SINGLE_ENTRY", entry)
    monkeypatch.setattr(single, "_ensure_policy_symlink", lambda **kw: None)
    hydra_state = SimpleNamespace(runtime=SimpleNamespace(choices={"task": "test"}),
                                  overrides=SimpleNamespace(task=[]))
    monkeypatch.setattr(single.HydraConfig, "get", lambda: hydra_state)
    cfg = OmegaConf.create(dict(
        ckpt=str(checkpoint), gpu_id=0, seed=42, mixed_precision="bf16",
        MULTIRUN=dict(num_gpus=1, max_tasks_per_gpu=1),
        EVALUATION=dict(robotwin_root=str(robotwin), output_dir=str(tmp_path / "durable/runs/pair/h64"),
            task_name="click_alarmclock", task_config="demo_clean", policy_name="fastwam_policy",
            instruction_type="unseen", eval_num_episodes=1, device="cuda", dataset_stats_path=str(stats),
            action_horizon=64, replan_steps=24, num_inference_steps=10, sigma_shift=5.,
            text_cfg_scale=1., negative_prompt="", rand_device="cpu", tiled=False,
            timing_enabled=False, horizon_audit_enabled=True, skip_get_obs_within_replan=True)))
    return cfg, source


@pytest.mark.parametrize("relative", [False, True])
def test_single_honors_full_path_and_preserves_both_conditions(setup, monkeypatch, relative):
    cfg, source = setup
    if relative:
        cfg.EVALUATION.output_dir = "relative/evidence/h64"
    output = Path(cfg.EVALUATION.output_dir)
    if not output.is_absolute():
        output = source / output
    calls = []
    def fake_popen(command, **kwargs):
        destination = ast.literal_eval(command[command.index("--eval_output_dir") + 1])
        calls.append(Path(destination))
        return SimpleNamespace(stdout=["fake successful simulator output\n"], wait=lambda: 0)
    monkeypatch.setattr(single.subprocess, "Popen", fake_popen)
    for phase in ("demo_clean", "demo_randomized"):
        cfg.EVALUATION.task_config = phase
        single.main.__wrapped__(cfg)
        assert (output / f"eval_config_click_alarmclock_{phase}.yaml").is_file()
        assert len(list(output.glob(f"eval_click_alarmclock_{phase}_*.log"))) == 1
    assert calls == [output / "click_alarmclock"] * 2
    assert not (source / "evaluate_results").exists()


@pytest.mark.parametrize("module", [single, manager])
def test_reject_filesystem_root_output(setup, module):
    cfg, _ = setup
    cfg.EVALUATION.output_dir = "/"
    with pytest.raises(ValueError, match="filesystem root"):
        module.main.__wrapped__(cfg)


@pytest.mark.parametrize("relative", [False, True])
def test_manager_forwards_same_full_path_and_reads_results_there(setup, monkeypatch, relative):
    cfg, source = setup
    if relative:
        cfg.EVALUATION.output_dir = "relative/evidence/h32"
    output = Path(cfg.EVALUATION.output_dir)
    if not output.is_absolute():
        output = source / output
    destinations = []
    def fake_popen(command, **kwargs):
        values = dict(item.split("=", 1) for item in command[2:])
        destination = Path(values["EVALUATION.output_dir"])
        destinations.append(destination)
        phase = values["EVALUATION.task_config"]
        task_dir = destination / values["EVALUATION.task_name"]
        task_dir.mkdir(parents=True, exist_ok=True)
        name = "_result_clean.txt" if phase == "demo_clean" else "_result_random.txt"
        (task_dir / name).write_text("1.0\n")
        return SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(manager.subprocess, "Popen", fake_popen)
    manager.main.__wrapped__(cfg)
    assert destinations == [output, output]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["overall"] == dict(clean_mean_success_rate=1., random_mean_success_rate=1.)
    assert (output / "manager.log").is_file()
    assert not (source / "evaluate_results").exists()
