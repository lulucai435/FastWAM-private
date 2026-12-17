import ast
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fastwam.utils.training_initialization import initialize_training_weights, validate_initial_weights
from fastwam.utils.config_resolvers import register_default_resolvers


def model():
    return SimpleNamespace(mot=torch.nn.Linear(2, 3), proprio_encoder=torch.nn.Linear(1, 2))


def payload(source):
    return dict(mot=source.mot.state_dict(), proprio_encoder=source.proprio_encoder.state_dict(), step=29355)


def test_warm_start_preserves_parameter_identity_and_new_optimizer_updates_loaded_weights(tmp_path):
    source, target = model(), model()
    with torch.no_grad():
        for module in (source.mot, source.proprio_encoder):
            for parameter in module.parameters():
                parameter.fill_(0.25)
    path = tmp_path / "release.pt"
    torch.save(payload(source), path)
    ids = [id(p) for p in target.mot.parameters()]
    record = initialize_training_weights(target, path)
    assert record["source_step"] == 29355 and not record["optimizer_restored"]
    assert ids == [id(p) for p in target.mot.parameters()]
    for section in ("mot", "proprio_encoder"):
        for a, b in zip(getattr(source, section).parameters(), getattr(target, section).parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    optimizer = torch.optim.AdamW(target.mot.parameters(), lr=1e-3)
    assert not optimizer.state
    target.mot(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    assert torch.all(target.mot.weight < 0.25)


@pytest.mark.parametrize("damage", ["missing_mot", "missing_proprio", "missing_key", "unexpected_key", "shape"])
def test_strict_validation_rejects_incomplete_weights_before_mutation(tmp_path, damage):
    source, target = model(), model()
    data = payload(source)
    before = target.mot.weight.detach().clone()
    if damage == "missing_mot":
        del data["mot"]
    elif damage == "missing_proprio":
        del data["proprio_encoder"]
    elif damage == "missing_key":
        del data["mot"]["bias"]
    elif damage == "unexpected_key":
        data["mot"]["extra"] = torch.zeros(1)
    else:
        data["proprio_encoder"]["weight"] = torch.zeros(9)
    path = tmp_path / "bad.pt"
    torch.save(data, path)
    with pytest.raises(ValueError):
        initialize_training_weights(target, path)
    torch.testing.assert_close(target.mot.weight, before, rtol=0, atol=0)


def test_resume_conflict_and_absent_warm_start():
    with pytest.raises(ValueError, match="mutually exclusive"):
        initialize_training_weights(model(), "/unused", resume="state_dir")
    assert initialize_training_weights(model(), None, resume="state_dir") is None


def test_trainer_initializes_before_adamw_and_deepspeed():
    tree = ast.parse((ROOT / "src/fastwam/trainer.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Wan22Trainer")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(init) if isinstance(n, ast.Call)}
    assert calls["initialize_training_weights"] < calls["torch.optim.AdamW"] < calls["self.accelerator.prepare"]


def test_finetune_config_requires_budget_and_keeps_h64_scientific_settings(monkeypatch):
    from omegaconf.errors import InterpolationResolutionError
    register_default_resolvers()
    monkeypatch.delenv("H64_FINETUNE_MAX_STEPS", raising=False)
    for key in ("FASTWAM_ROBOTWIN_INIT_CHECKPOINT", "FASTWAM_ROBOTWIN_DATA", "FASTWAM_ROBOTWIN_STATS"):
        monkeypatch.setenv(key, "/test/" + key)
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="train", overrides=["task=robotwin_uncond_3cam_384_h64_finetune"])
    with pytest.raises(InterpolationResolutionError):
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg.max_steps = 2
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert cfg.resume is None and cfg.init_checkpoint.endswith("FASTWAM_ROBOTWIN_INIT_CHECKPOINT")
    assert cfg.batch_size * cfg.gradient_accumulation_steps == 64
    assert cfg.learning_rate == 1e-5
    assert cfg.model.skip_dit_load_from_pretrain and cfg.model.load_text_encoder
    assert cfg.model.action_scheduler.train_shift == cfg.model.action_scheduler.infer_shift == 5
    for split in ("train", "val"):
        data = cfg.data[split]
        assert data.num_frames == 65 and data.action_video_freq_ratio == 4
        assert not data.skip_padding_as_possible and not data.use_text_embed_cache
        assert data.processor.action_output_dim == data.processor.proprio_output_dim == 14


def test_finetune_worker_is_bounded_and_resumes_without_reinitializing():
    script = ROOT / "scripts/robotwin_h64_finetune_preflight_worker.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    source = script.read_text()
    assert "90m" in source and "--kill-after=30s" in source
    assert "max_steps=2" in source and "max_steps=3 init_checkpoint=null" in source
    assert "train/checkpoints/state/step_000002" in source
    assert "H64_INIT_CHECKPOINT_SHA256" in source
    assert "verify_robotwin_h64_preflight.py" in source


def test_training_throughput_accounts_for_accumulation():
    tree = ast.parse((ROOT / "src/fastwam/trainer.py").read_text())
    train = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train")
    assignment = next(n for n in ast.walk(train) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "samples_per_sec" for t in n.targets))
    formula = compile(ast.Expression(assignment.value), "<throughput>", "eval")
    for microbatch, world_size, accumulation in ((8, 1, 8), (16, 8, 8), (1, 1, 1)):
        trainer = SimpleNamespace(batch_size=microbatch, gradient_accumulation_steps=accumulation,
                                  accelerator=SimpleNamespace(num_processes=world_size))
        value = eval(formula, {"self": trainer, "steps_per_sec": 0.5})
        assert value == 0.5 * microbatch * world_size * accumulation
    source = ast.unparse(train)
    assert "'performance/samples_per_sec': samples_per_sec" in source
