import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from robotwin_h64_batch_probe import ACCELERATE_CONFIGS, failure_details, search_batches, sweep


def test_failure_details_retains_stack_without_frame_locals():
    def failing_operation():
        private_frame_value = "do-not-serialize-this-local"
        raise RuntimeError("allocation failed")

    try:
        failing_operation()
    except RuntimeError as exc:
        result = failure_details(exc)
    assert result["error_type"] == "RuntimeError"
    assert result["error"] == "allocation failed"
    assert "failing_operation" in result["traceback"]
    assert "RuntimeError: allocation failed" in result["traceback"]
    assert "do-not-serialize-this-local" not in result["traceback"]


def test_both_failure_paths_record_stack_and_preserve_oom_classification():
    tree = ast.parse((ROOT / "scripts/robotwin_h64_batch_probe.py").read_text())
    trial = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_trial")
    handlers = [n for n in ast.walk(trial) if isinstance(n, ast.ExceptHandler)]
    assert [ast.unparse(h.type) for h in handlers] == ["torch.cuda.OutOfMemoryError", "Exception"]
    for handler in handlers:
        assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "failure_details" for n in ast.walk(handler))
    assert any(isinstance(n, ast.Raise) for n in ast.walk(handlers[1]))


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 7, 15, 16, 19, 31, 32, 40])
def test_bounded_search_brackets_capacity_without_repeating(limit):
    calls = []
    def trial(batch):
        assert batch not in calls and 1 <= batch <= 32
        calls.append(batch)
        return dict(batch=batch, status="ok" if batch <= limit else "cuda_oom")
    result = search_batches(trial)
    assert result["largest_tested_passing_batch"] == min(limit, 32)
    assert result["ceiling_reached"] == (limit >= 32)
    assert result["smallest_tested_oom_batch"] == (limit + 1 if limit < 32 else None)
    assert len(calls) <= 10


def test_application_errors_are_not_oom_or_capacity_bounds():
    with pytest.raises(RuntimeError, match="Non-OOM"):
        search_batches(lambda batch: dict(status="error", batch=batch))


def test_probe_keeps_production_train_loop_and_no_offload():
    source = (ROOT / "scripts/robotwin_h64_batch_probe.py").read_text()
    tree = ast.parse(source)
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "ProbeTrainer")
    assert {n.name for n in cls.body if isinstance(n, ast.FunctionDef)} == {"save_checkpoint", "_wandb_log"}
    assert 'scripts/accelerate_configs/accelerate_zero2_ds.yaml' in source
    assert '"gradient_accumulation_steps=1"' in source
    assert '"max_steps=3"' in source and '"model.load_text_encoder=false"' in source
    assert "except torch.cuda.OutOfMemoryError" in source
    assert "records[1:]" in source  # warmup excluded from timing
    assert "trainer.train()" in source
    assert '== optimizer_offload' in source
    subprocess.run(["bash", "-n", str(ROOT / "scripts/robotwin_h64_batch_probe_worker.sh")], check=True)


@pytest.mark.parametrize("offload", ["none", "cpu"])
def test_sweep_forwards_selected_mode_and_reports_it(tmp_path, monkeypatch, offload):
    import robotwin_h64_batch_probe as probe
    def launch(command, **kwargs):
        assert command[command.index("--config_file") + 1] == ACCELERATE_CONFIGS[offload]
        assert command[command.index("--optimizer-offload") + 1] == offload
        assert command[command.index("--num_processes") + 1] == "1"
        target = tmp_path / "bs1"
        target.mkdir()
        (target / "result.json").write_text(json.dumps(dict(status="cuda_oom", batch=1)))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(probe.subprocess, "run", launch)
    sweep(tmp_path, offload)
    report = json.loads((tmp_path / "BATCH_CAPACITY.json").read_text())
    assert report["optimizer_offload"] == offload
    assert report["largest_tested_passing_batch"] == 0


def test_cpu_mode_only_offloads_optimizer_and_preserves_zero2():
    config = json.loads((ROOT / "scripts/ds_configs/ds_h64_smoke_cpu_offload.json").read_text())
    assert config["zero_optimization"]["stage"] == 2
    assert config["zero_optimization"]["offload_optimizer"]["device"] == "cpu"
    assert config["zero_optimization"]["offload_param"]["device"] == "none"
