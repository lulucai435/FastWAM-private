"""Strict weights-only warm start, to be called before optimizer construction."""
from pathlib import Path

import torch


def validate_initial_weights(model, payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("mot"), dict):
        raise ValueError("Warm start requires a complete FastWAM `mot` checkpoint")
    modules = {"mot": model.mot}
    proprio = getattr(model, "proprio_encoder", None)
    if proprio is not None:
        modules["proprio_encoder"] = proprio
    elif "proprio_encoder" in payload:
        raise ValueError("Checkpoint has proprio weights but model has no proprio encoder")
    # Validate every section before copying any tensors into the model.
    for section, module in modules.items():
        actual = payload.get(section)
        if not isinstance(actual, dict):
            raise ValueError(f"Missing checkpoint section: {section}")
        expected = module.state_dict()
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        if missing or unexpected:
            raise ValueError(f"{section}: missing={missing[:10]}, unexpected={unexpected[:10]}")
        for name, target in expected.items():
            value = actual[name]
            if not torch.is_tensor(value) or value.shape != target.shape:
                raise ValueError(f"{section}.{name}: checkpoint tensor shape mismatch")
    return modules


def initialize_training_weights(model, checkpoint, *, resume=None):
    if not checkpoint:
        return None
    if resume:
        raise ValueError("init_checkpoint and resume are mutually exclusive; use init_checkpoint=null for full-state resume")
    path = Path(str(checkpoint)).resolve(strict=True)
    if not path.is_file():
        raise ValueError("init_checkpoint must be a weights file, not a training-state directory")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    modules = validate_initial_weights(model, payload)
    for section, module in modules.items():
        # In-place copy preserves the parameter objects subsequently given to AdamW.
        module.load_state_dict(payload[section], strict=True)
    return dict(checkpoint=str(path), source_step=payload.get("step"),
                sections=list(modules), optimizer_restored=False,
                loaded_before_optimizer=True)
