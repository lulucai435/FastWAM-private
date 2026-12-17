import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_robotwin_h64_finetune_stage import verify


@pytest.fixture
def artifacts(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    write("data_validation.json", '{"passed":true}')
    write("runtime.json", '{"gpu_count":1}')
    write("hardware.csv", "one GPU fixture")
    cfg = dict(batch_size=8, gradient_accumulation_steps=8, max_steps=100, save_every=50,
               learning_rate=1e-5, mixed_precision="bf16", resume=None, eval_every=0,
               init_checkpoint="/release.pt", model={"load_text_encoder": True},
               data={s: dict(num_frames=65, use_text_embed_cache=False) for s in ("train", "val")})
    write("train/config.yaml", OmegaConf.to_yaml(cfg))
    write("train/initialization.json", json.dumps(dict(loaded_before_optimizer=True,
          optimizer_restored=False, checkpoint="/release.pt", sections=["mot", "proprio_encoder"])))
    write("train_console.log", "\n".join(f"epoch=0 step={n}/100 loss=0.5" for n in range(1, 101)))
    for step in (50, 100):
        state = f"train/checkpoints/state/step_{step:06d}"
        write(f"{state}/trainer_state.json", json.dumps(dict(global_step=step, epoch=0, batch_in_epoch=step*8)))
        for name in ("scheduler.bin", "random_states_0.pkl", "pytorch_model/mp_rank_00_model_states.pt",
                     "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"):
            write(f"{state}/{name}", "nonempty fixture")
        write(f"train/checkpoints/weights/step_{step:06d}.pt", "nonempty fixture")
    return tmp_path


def test_stage_success(artifacts):
    result = verify(artifacts, "/release.pt")
    assert result["completed"] and not result["policy_quality_verified"]
    assert result["checkpoints"] == [50, 100]


@pytest.mark.parametrize("damage", ["missing_step", "nan", "wrong_batch", "empty_optimizer", "wrong_init"])
def test_reject_incomplete_stage(artifacts, damage):
    if damage in {"missing_step", "nan"}:
        log = artifacts / "train_console.log"
        log.write_text(log.read_text().replace("epoch=0 step=50/100 loss=0.5", "" if damage == "missing_step" else "epoch=0 step=50/100 loss=nan"))
    elif damage == "wrong_batch":
        path = artifacts / "train/config.yaml"
        cfg = OmegaConf.load(path)
        cfg.batch_size = 1
        OmegaConf.save(cfg, path)
    elif damage == "empty_optimizer":
        next(artifacts.rglob("*optim_states.pt")).write_text("")
    else:
        (artifacts / "train/initialization.json").write_text('{"loaded_before_optimizer":false,"optimizer_restored":false}')
    with pytest.raises(ValueError):
        verify(artifacts, "/release.pt")


def test_periodic_save_skips_final_save_boundary():
    tree = ast.parse((ROOT / "src/fastwam/trainer.py").read_text())
    guard = next(n.test for n in ast.walk(tree) if isinstance(n, ast.If)
                 and "self.save_every > 0" in ast.unparse(n.test))
    code = compile(ast.Expression(guard), "save_guard", "eval")
    saves = []
    for step in range(1, 101):
        ctx = SimpleNamespace(save_every=50, global_step=step, max_steps=100)
        if eval(code, {"self": ctx}):
            saves.append(step)
        if step >= ctx.max_steps:
            saves.append(step)
    assert saves == [50, 100]


def test_worker_is_bounded_and_uses_approved_budget():
    worker = (ROOT / "scripts/robotwin_h64_finetune_stage_worker.sh").read_text()
    assert "8h bash" in worker and "max_steps=100 save_every=50" in worker
    assert "verify_robotwin_h64_finetune_stage.py" in worker
    assert "resume=" not in worker
