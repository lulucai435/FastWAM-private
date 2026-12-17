"""Submit one new 50×10 arm with the exact SCO resource and runtime template."""
import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent / "acs50_joint_20261129_v1"
sys.path.insert(0, str(JOINT))
spec = importlib.util.spec_from_file_location("joint_submission", JOINT / "submit.py")
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
joint.ROOT = ROOT
joint.NAME = "fastwam-weighted97-shared50-1129"
arm = "weighted97"


def seal(target):
    assert target == arm
    # Reuse the admission/runtime pins of the parent arm, replacing only files
    # whose path moves with this experiment. Keep the parent bank as evidence.
    paths = {ROOT / "prepare.py", ROOT / "submit.py", ROOT / "worker.py", ROOT / "COHORT.json",
             ROOT / "bank/SCHEDULES.json", JOINT / "submit.py", JOINT / "bank/SCHEDULES.json",
             JOINT / "COHORT.json"}
    for source in (JOINT / "jobs/fixed165/CODE.sha256").read_text().splitlines():
        digest, name = source.split("  ", 1)
        filename = Path(name)
        assert joint.sha(filename) == digest, filename
        paths.add(filename)
    paths.update(p for p in (ROOT / "routes").iterdir() if p.suffix in (".sh", ".py"))
    values = "".join(f"{joint.sha(p)}  {p}\n" for p in sorted(paths))
    receipt = ROOT / "jobs" / arm / "CODE.sha256"
    if receipt.exists():
        assert receipt.read_text() == values
    else:
        receipt.write_text(values)
    return receipt


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--status", action="store_true")
    args.add_argument("--resume-after")
    opts = args.parse_args()
    bank = joint.read(ROOT / "bank/SCHEDULES.json")
    assert bank["comparison"]["moves"] > 0
    joint.seal = seal
    joint.reconcile(arm, opts.status, opts.resume_after)
