"""Serialize the 50-task calibration and paired SR experiment on the local GPU."""

import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "jobs"
PREVIOUS = ROOT.parent / "task_terminal97_compare_v1"
GPU_LOCKS = (
    PREVIOUS / "closed_loop/jobs/queue.lock",
    PREVIOUS / "jobs/gpu_queue.lock",
    ROOT.parent / "first_plan_complete120_20261125_v1/jobs/worker.lock",
)
STATUS = JOBS / "GPU_STATUS.json"


def record(phase, **values):
    value = dict(phase=phase, pid=os.getpid(),
                 updated=dt.datetime.now().astimezone().isoformat(timespec="seconds"), **values)
    temp = STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(STATUS)
    print(value["updated"], phase, values, flush=True)


def lock(stack, path):
    handle = stack.enter_context(path.open("a+"))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle.fileno()


def main():
    JOBS.mkdir(exist_ok=True)
    with contextlib.ExitStack() as own:
        try:
            own_fd = lock(own, JOBS / "dispatcher.lock")
        except BlockingIOError:
            print("A dispatcher or its worker already holds this run.", flush=True)
            return
        waiting = None
        try:
            while True:
                with contextlib.ExitStack() as gpu:
                    fds = [own_fd]
                    for path in GPU_LOCKS:
                        try:
                            fds.append(lock(gpu, path))
                        except BlockingIOError:
                            reason = str(path)
                            break
                    else:
                        # Respect compute processes outside the FastWAM file-lock protocol.
                        active = subprocess.check_output(
                            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                             "--format=csv,noheader,nounits"], text=True).strip()
                        if active:
                            reason = "GPU 0 compute PID(s): " + active.replace("\n", ",")
                        else:
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
                            for phase, script in (("calibration", ROOT / "run_calibration.sh"),
                                                  ("closed_loop_sr", ROOT / "closed_loop/queue_local.sh")):
                                record(phase, script=str(script))
                                subprocess.run(["bash", str(script)], cwd=ROOT, env=env,
                                               pass_fds=tuple(fds), check=True)
                            record("complete")
                            return
                if reason != waiting:
                    record("waiting_for_local_gpu", occupied=reason)
                    waiting = reason
                time.sleep(20)
        except Exception as error:
            record("failed", error=str(error))
            raise


if __name__ == "__main__":
    main()
