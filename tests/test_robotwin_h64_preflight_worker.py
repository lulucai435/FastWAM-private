"""Offline checks for bounded text encoding in the single-GPU smoke script."""
import ast
from pathlib import Path
import subprocess

import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_command_uses_online_text_for_both_phases():
    path = ROOT / "scripts/robotwin_h64_preflight_worker.sh"
    subprocess.run(["bash", "-n", str(path)], check=True)
    source = path.read_text()
    assert "precompute_text_embeds.py" not in source
    assert "FASTWAM_TEXT_CACHE" not in source
    assert "data.train.use_text_embed_cache=false" in source
    assert "data.val.use_text_embed_cache=false" in source
    assert "model.load_text_encoder=true" in source
    assert source.count('scripts/train.py "${common[@]}"') == 2
    assert "max_steps=2" in source and "max_steps=3" in source
    assert "step_000002" in source and "step_000003" in source
    common = source.split("common=(", 1)[1].split("\n)", 1)[0]
    overrides = [line.strip() for line in common.splitlines()
                 if line.strip() and not line.strip().startswith(("#", '"'))]
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="train", overrides=overrides)
    assert not cfg.data.train.use_text_embed_cache and not cfg.data.val.use_text_embed_cache
    assert cfg.model.load_text_encoder and cfg.model.tokenizer_max_len == 128
    assert cfg.data.train.num_frames == cfg.data.val.num_frames == 65


def test_existing_train_mode_freezes_text_encoder_and_dropout():
    # Execute the actual lightweight method without importing the GPU trainer.
    tree = ast.parse((ROOT / "src/fastwam/trainer.py").read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef)
                  and node.name == "_apply_dit_only_train_mode")
    method.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "trainer.py", "exec"), namespace)
    model = torch.nn.Module()
    model.text_encoder = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))
    model.dit = torch.nn.Linear(2, 2)
    model.proprio_encoder = torch.nn.Linear(2, 2)
    model.train()
    namespace[method.name](model)
    assert not model.text_encoder.training
    assert not model.text_encoder[1].training
    assert all(not p.requires_grad for p in model.text_encoder.parameters())
    assert model.dit.training and model.proprio_encoder.training
    assert all(p.requires_grad for p in model.dit.parameters())
