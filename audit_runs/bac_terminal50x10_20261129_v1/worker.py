"""Run the corrected BAC arm on canonical scenes; completed native receipts survive preemption."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from analyze import report
from common import ROOT, pair_path, protocol, read, sha, verify, write
from runner import run_arm


def main():
    verify()
    out = ROOT / "jobs"
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    os.environ.update(SR_SHARD="bac_terminal_" + attempt, ROLLOUT_ATTEMPT=attempt,
                      CUDA_VISIBLE_DEVICES="0", NVIDIA_DRIVER_CAPABILITIES="all")
    os.environ["LD_LIBRARY_PATH"] = "/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ.pop("ACS_ADMISSION_ONLY", None)
    cohort = read(ROOT / "COHORT.json")["tasks"]
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True).strip()
        assert len(inv.splitlines()) == 1 and "H100" in inv
        logfile = out / "attempts" / (attempt + ".log")
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open("x", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            print(inv, flush=True)
            subprocess.run(["bash", str(ROOT / "runtime_env.sh"), "-c",
                            "import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701; print(torch.cuda.get_device_name(0))"], check=True)
            pending_tasks = protocol()["tasks"]
            for visit in (1, 2):
                failures = {}
                for task in pending_tasks:
                    for i, r in enumerate(cohort[task]):
                        assert sha(pair_path(task, i)) == r["pair_sha256"]
                    write(out / "WORKER_STATUS.json", dict(phase="evaluating", task=task, attempt=attempt,
                                                           gpu=inv, visit=visit, log=str(logfile)))
                    try:
                        assert run_arm(task, range(10), attempt + "_" + str(visit), "author_terminal")
                    except Exception as exc:
                        failures[task] = repr(exc)
                        print("TASK_ERROR", task, repr(exc), flush=True)
                    report()
                if not failures:
                    break
                pending_tasks = list(failures)
            result = report()
            done = result["completed"] == 500
            write(out / "WORKER_STATUS.json", dict(phase="complete" if done else "partial", completed=result["completed"],
                                                   attempt=attempt, gpu=inv, log=str(logfile), errors=failures))
            return int(not done)


if __name__ == "__main__":
    sys.exit(main())
