"""CPU-only verification of existing finite H64 smoke outputs; never runs training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TRAIN_RECORD = re.compile(r"\bepoch=\d+\s+step=(\d+)/(\d+)\s+loss=(\S+)")


def parse_training_records(text):
    # Rich(markup=True) consumes [train] as markup. Parse the stable payload,
    # not its optional presentation tag; allow ANSI and whitespace wrapping.
    text = ANSI.sub("", text)
    return [(int(step), int(total), loss) for step, total, loss in TRAIN_RECORD.findall(text)]


def verify(root):
    root = Path(root).resolve()
    evidence = {}

    def nonempty(path):
        path = root / path
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty evidence: {path}")
        evidence[str(path.relative_to(root))] = {"bytes": path.stat().st_size}
        return path

    def read(path):
        path = nonempty(path)
        raw = path.read_bytes()
        evidence[str(path.relative_to(root))]["sha256"] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    if json.loads(read("data_validation.json")).get("passed") is not True:
        raise ValueError("Data boundary validation did not pass")
    runtime = json.loads(read("runtime.json"))
    read("hardware.csv")
    results = {}
    for phase, expected in (("train", [1, 2]), ("resume", [3])):
        log = read(f"{phase}_console.log")
        records = parse_training_records(log)
        if [step for step, _, _ in records] != expected:
            raise ValueError(f"{phase}: expected exactly {expected}, got {records}")
        if any(total != expected[-1] for _, total, _ in records):
            raise ValueError(f"{phase}: unexpected max_steps")
        losses = [float(loss) for _, _, loss in records]
        if not all(math.isfinite(loss) for loss in losses):
            raise ValueError(f"{phase}: nonfinite loss")
        tag = f"step_{expected[-1]:06d}"
        state_dir = f"{phase}/checkpoints/state/{tag}"
        state = json.loads(read(f"{state_dir}/trainer_state.json"))
        if state.get("global_step") != expected[-1]:
            raise ValueError(f"{phase}: wrong checkpoint global_step")
        nonempty(f"{phase}/checkpoints/weights/{tag}.pt")
        # This smoke uses the pinned one-rank BF16 ZeRO-2 checkpoint layout.
        for name in ("scheduler.bin", "random_states_0.pkl",
                     "pytorch_model/mp_rank_00_model_states.pt",
                     "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"):
            nonempty(f"{state_dir}/{name}")
        if phase == "resume":
            normalized = " ".join(re.sub(r"\b[\w./-]+\.py:\d+", "", ANSI.sub("", log)).split())
            if "DeepSpeed Model and Optimizer loaded" not in normalized:
                raise ValueError("Resume did not report loading full model/optimizer state")
            if "Restored dataloader progress:" not in normalized:
                raise ValueError("Resume did not report restoring dataloader progress")
        results[phase] = {"steps": expected, "losses": losses, "trainer_state": state}
    return dict(passed=True, training_steps=[1, 2], resumed_steps=[3],
                scope="single-GPU checkpoint/resume artifact check; batch configuration not validated by this verifier",
                exact_scale_preflight_passed=False, results=results,
                root=str(root), runtime=runtime, evidence=evidence,
                checkpoint_check="nonempty files and trainer state; actual resume evidenced by logs; no full tensor integrity scan",
                verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                verified_at=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--posthoc-job-id")
    args = parser.parse_args()
    if args.posthoc_job_id and args.output is None:
        parser.error("Post-hoc verification requires a separate explicit --output")
    output = args.output or args.root / "PREFLIGHT_PASSED.json"
    if args.posthoc_job_id and output.resolve() == (args.root / "PREFLIGHT_PASSED.json").resolve():
        parser.error("Do not replace the failed worker's original completion marker")
    report = verify(args.root)
    report["verification_mode"] = "posthoc_artifact_check" if args.posthoc_job_id else "worker_final_check"
    if args.posthoc_job_id:
        report.update(job_id=args.posthoc_job_id, original_platform_state="FAILED",
                      platform_state_changed=False, gpu_rerun=False)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"passed": True, "output": str(output), "results": report["results"]}))


if __name__ == "__main__":
    main()
