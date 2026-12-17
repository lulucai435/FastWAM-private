"""Run the native FastWAM control on the local GPU. SCO owns BAC calibration and scoring."""

from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from report import ACS, ROOT, digest, read, report


JOBS = ROOT / "jobs"
OLD = ROOT.parent / "task_terminal97_compare_v1"
GPU_LOCKS = (ACS.parent/"jobs/paired_resume.lock", ACS.parent/"jobs/dispatcher.lock",
             ACS/"jobs/queue.lock", OLD/"closed_loop/jobs/queue.lock",
             OLD/"jobs/gpu_queue.lock", ROOT.parent/"first_plan_complete120_20261125_v1/jobs/worker.lock")


def status(phase, **fields):
    data = dict(phase=phase, pid=os.getpid(), arm="full300", execution_site="local",
                updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                **fields)
    path = JOBS/"STATUS.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")
    tmp.replace(path)
    print(data["updated"], phase, fields, flush=True)


def take_lock(stack, path):
    handle = stack.enter_context(path.open("a+"))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle.fileno()


def run_gpu(fds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    signed = read(ROOT/"CALIBRATION_COMPLETE.json")
    assert (signed["states"], signed["episodes"], signed["tasks"]) == (1200, 400, 50)
    assert signed["schedules_sha256"] == digest(ROOT/"SCHEDULES.json")
    status("closed_loop")
    code = subprocess.run(["bash", str(ROOT/"closed_loop/queue_local.sh"), "--arm", "full300"],
                          cwd=ROOT, env=env, pass_fds=tuple(fds)).returncode
    counts = report()
    if code == 75:
        return False
    if code or counts["completed"]["full300"] != 100:
        raise RuntimeError(f"Closed-loop return code {code}, validated counts {counts}")
    status("complete", **counts)
    return True


def main():
    JOBS.mkdir(exist_ok=True)
    with ExitStack() as worker:
        try:
            owner_fd = take_lock(worker, JOBS/"queue.lock")
        except BlockingIOError:
            print("Worker already active", flush=True)
            return
        try:
            waiting = None
            seen_pairs = None
            while True:
                if not (ROOT/"CALIBRATION_COMPLETE.json").is_file():
                    reason = "SCO BAC calibration receipt for the shared scoring manifest"
                    if waiting != reason:
                        status("waiting", dependency=reason)
                        waiting = reason
                    time.sleep(60)
                    continue
                if seen_pairs is not None:
                    current = {p for p in (ACS/"pairs").glob("*/[0-9][0-9][0-9][0-9].json")}
                    if current == seen_pairs:
                        time.sleep(60)
                        continue
                    seen_pairs = None
                with ExitStack() as gpu:
                    fds = [owner_fd]
                    for path in GPU_LOCKS:
                        try:
                            fds.append(take_lock(gpu, path))
                        except BlockingIOError:
                            reason = str(path)
                            break
                    else:
                        active = subprocess.check_output(["nvidia-smi","-i","0","--query-compute-apps=pid",
                                                          "--format=csv,noheader,nounits"], text=True).strip()
                        if active:
                            reason = "GPU 0 active PIDs: " + active.replace("\n",",")
                        else:
                            # Take a snapshot before scoring so a pair published mid-run wakes us.
                            before = {p for p in (ACS/"pairs").glob("*/[0-9][0-9][0-9][0-9].json")}
                            if run_gpu(fds):
                                return
                            seen_pairs = before
                            reason = "remaining canonical scenes from the ACS97 study"
                if waiting != reason:
                    status("waiting", dependency=reason)
                    waiting = reason
                time.sleep(60)
        except Exception as err:
            status("failed", error=str(err))
            raise


if __name__ == "__main__":
    main()
