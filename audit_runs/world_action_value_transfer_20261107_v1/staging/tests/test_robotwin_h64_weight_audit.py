import copy
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_robotwin_h64_weights import audit_tensors, audit_checkpoint, digest


def payloads():
    reference = dict(step=29355, mot={"weight": torch.arange(9, dtype=torch.bfloat16).reshape(3, 3),
                                     "bias": torch.zeros(3, dtype=torch.bfloat16)},
                     proprio_encoder={"weight": torch.ones(2, dtype=torch.bfloat16)})
    trained = copy.deepcopy(reference)
    trained["step"] = 50
    trained["mot"]["weight"][2, 2] += 0.5
    trained["proprio_encoder"]["weight"][0] += 1
    return trained, reference


@pytest.mark.parametrize("chunk", [1, 2, 7, 262144])
def test_full_tensor_chunk_audit(chunk):
    trained, reference = payloads()
    result = audit_tensors(trained, reference, chunk_elements=chunk)
    assert result["passed"] and result["full_weights_tensor_scan"]
    assert result["total_elements"] == 14 and result["total_changed_elements"] == 2
    assert result["tensors_checked"] == 3
    assert result["per_tensor"]["mot.weight"]["max_abs_delta"] == 0.5
    assert not result["policy_quality_verified"] and not result["optimizer_state_tensor_scan"]


@pytest.mark.parametrize("section,value", [("mot", float("nan")), ("mot", float("inf")),
                                          ("proprio_encoder", -float("inf"))])
def test_nonfinite_anywhere_fails_with_json_evidence(section, value):
    trained, reference = payloads()
    trained[section]["weight"].view(-1)[-1] = value
    result = audit_tensors(trained, reference, chunk_elements=2)
    assert not result["passed"] and not result["all_weights_finite"]
    assert result["per_tensor"][section + ".weight"]["trained_nonfinite"] == 1
    json.dumps(result, allow_nan=False)


def test_unchanged_weights_not_counted_as_training_evidence():
    _, reference = payloads()
    result = audit_tensors(reference, reference)
    assert result["all_weights_finite"] and not result["passed"]
    assert not result["weights_changed_from_reference"]


@pytest.mark.parametrize("damage", ["section", "key", "shape", "dtype", "noncontiguous"])
def test_metadata_rejected(damage):
    trained, reference = payloads()
    if damage == "section":
        del trained["proprio_encoder"]
    elif damage == "key":
        trained["mot"]["extra"] = torch.ones(1)
    elif damage == "shape":
        trained["mot"]["weight"] = torch.zeros(1)
    elif damage == "dtype":
        trained["mot"]["weight"] = trained["mot"]["weight"].float()
    else:
        trained["mot"]["weight"] = trained["mot"]["weight"].T
    with pytest.raises(ValueError):
        audit_tensors(trained, reference)


def test_saved_checkpoint_requires_complete_state_and_authentic_reference(tmp_path):
    trained, reference = payloads()
    ref = tmp_path / "reference.pt"
    torch.save(reference, ref)
    weights = tmp_path / "train/checkpoints/weights/step_000050.pt"
    weights.parent.mkdir(parents=True)
    torch.save(trained, weights)
    with pytest.raises(FileNotFoundError):
        audit_checkpoint(tmp_path, 50, ref, digest(ref))
    state = tmp_path / "train/checkpoints/state/step_000050/trainer_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(global_step=50, epoch=0, batch_in_epoch=400)))
    result = audit_checkpoint(tmp_path, 50, ref, digest(ref))
    assert result["passed"] and result["weights_sha256"] == digest(weights)
    with pytest.raises(ValueError, match="checksum"):
        audit_checkpoint(tmp_path, 50, ref, "incorrect")
    trained["step"] = 49
    torch.save(trained, weights)
    with pytest.raises(ValueError, match="step mismatch"):
        audit_checkpoint(tmp_path, 50, ref, digest(ref))


def test_chunk_budget_guard():
    trained, reference = payloads()
    with pytest.raises(ValueError, match="positive"):
        audit_tensors(trained, reference, 0)
