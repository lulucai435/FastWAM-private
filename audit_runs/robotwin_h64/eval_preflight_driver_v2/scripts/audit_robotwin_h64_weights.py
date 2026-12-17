"""CPU mmap/chunk audit of a completed weights save; not a policy-quality test."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit_tensors(trained, reference, chunk_elements=262144):
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    results = {}
    # Check all sections/keys/shapes before touching tensor values.
    for section in ("mot", "proprio_encoder"):
        a, b = trained.get(section), reference.get(section)
        if not isinstance(a, dict) or not isinstance(b, dict) or not a or set(a) != set(b):
            raise ValueError(f"Incomplete or mismatched checkpoint section: {section}")
        for name in a:
            x, y = a[name], b[name]
            if (not torch.is_tensor(x) or not torch.is_tensor(y) or x.shape != y.shape
                    or x.dtype != y.dtype or x.device.type != "cpu" or y.device.type != "cpu"):
                raise ValueError(f"Tensor metadata mismatch: {section}.{name}")
            if not x.is_contiguous() or not y.is_contiguous() or x.is_complex() or y.is_complex():
                raise ValueError(f"Audit requires contiguous real tensors: {section}.{name}")
    for section in ("mot", "proprio_encoder"):
        for name, tensor in trained[section].items():
            a, b = tensor.view(-1), reference[section][name].view(-1)
            bad_a = bad_b = changed = 0
            max_delta = 0.0
            for start in range(0, a.numel(), chunk_elements):
                x, y = a[start:start + chunk_elements], b[start:start + chunk_elements]
                nx, ny = int((~torch.isfinite(x)).sum()), int((~torch.isfinite(y)).sum())
                bad_a += nx
                bad_b += ny
                changed += int(torch.count_nonzero(x != y))
                if nx == ny == 0:
                    max_delta = max(max_delta, float((x.double() - y.double()).abs().max()))
            results[f"{section}.{name}"] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                elements=tensor.numel(), trained_nonfinite=bad_a, reference_nonfinite=bad_b,
                changed_elements=changed, max_abs_delta=None if bad_a or bad_b else max_delta)
    finite = all(r["trained_nonfinite"] == r["reference_nonfinite"] == 0 for r in results.values())
    changed = sum(r["changed_elements"] for r in results.values())
    return dict(passed=finite and changed > 0, all_weights_finite=finite,
                weights_changed_from_reference=changed > 0, total_changed_elements=changed,
                total_elements=sum(r["elements"] for r in results.values()),
                tensors_checked=len(results), per_tensor=results,
                full_weights_tensor_scan=True, optimizer_state_tensor_scan=False,
                master_weight_equality_verified=False, policy_quality_verified=False)


def audit_checkpoint(root, step, reference, reference_sha256):
    root, reference = Path(root).resolve(), Path(reference).resolve()
    weights = root / f"train/checkpoints/weights/step_{step:06d}.pt"
    state_path = root / f"train/checkpoints/state/step_{step:06d}/trainer_state.json"
    # Trainer writes this only after weights and Accelerate full-state save return.
    state = json.loads(state_path.read_text())
    if state != dict(global_step=step, epoch=0, batch_in_epoch=step * 8):
        raise ValueError("Completed checkpoint trainer state does not match reviewed single-GPU run")
    watched = (weights, reference, state_path)
    def signatures():
        return [(p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in watched]
    before = signatures()
    if digest(reference) != reference_sha256:
        raise ValueError("Reference checkpoint checksum mismatch")
    trained = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    original = torch.load(reference, map_location="cpu", weights_only=True, mmap=True)
    if trained.get("step") != step:
        raise ValueError("Weights payload step mismatch")
    report = audit_tensors(trained, original)
    report.update(weights=str(weights), reference=str(reference), step=step,
                  reference_sha256=reference_sha256, weights_sha256=digest(weights),
                  reference_source_step=original.get("step"), trainer_state=state,
                  verified_at=datetime.now(timezone.utc).isoformat())
    if signatures() != before:
        raise ValueError("Checkpoint/reference changed during audit")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=(2, 50, 100),
                        help="2 validates the completed warm-start preflight;50/100 audit stage1 saves")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    report = audit_checkpoint(args.root, args.step, args.reference, args.reference_sha256)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_tensor"}), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
