"""Run one policy over the 500 frozen RoboTwin initial scenes."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent
BASELINES = ROOT.parent / "bac50_10scenes_20261126_v1"
PYTHON = ROOT.parents[1] / ".venv/bin/python"
ARMS = ("full300", "bac75", "shared97", "task97", "stage_budget", "first165", "fixed165")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_scenes(cohort, task):
    pairs = Path(cohort["source_directory"]) / task
    for scene, row in enumerate(cohort["tasks"][task]):
        assert row["scene"] == scene
        assert sha(pairs / f"{scene:04d}.json") == row["pair_sha256"], (task, scene)


def run_baseline(arm, task, attempt):
    # Use the same native evaluators and genuine per-episode receipts as the
    # original 50x10 runs. run_arm locks only this task and policy.
    if str(BASELINES) not in sys.path:
        sys.path.insert(0, str(BASELINES))
    from common import cases, load_episode
    from runner import run_arm
    if not run_arm(task, range(10), attempt, arm):
        return 75
    episodes = [load_episode(task, c["case_id"]) for c in cases(task) if c["arm"] == arm]
    assert len(episodes) == 10 and all(episodes), (task, arm)
    return 0


def route_paths(arm, task, scene):
    name = f"{scene:04d}.json"
    return (ROOT/"runs"/arm/task/"episodes"/name, ROOT/"reuse"/arm/task/name)


def check_route(arm, task, rows):
    for c in rows:
        scene = c["scene"]
        episode, pointer = route_paths(arm, task, scene)
        if pointer.exists():
            item = read(pointer)
            assert item["pair_sha256"] == c["pair_sha256"]
            assert sha(Path(item["source"])) == item["source_sha256"]
        elif episode.exists():
            record = read(episode)
            assert record["pair_sha256"] == c["pair_sha256"] and type(record["success"]) is bool
        else:
            raise FileNotFoundError((arm, task, scene))


def run(arm):
    cohort = read(ROOT/"COHORT.json")
    assert len(cohort["tasks"]) == 50 and all(len(sc) == 10 for sc in cohort["tasks"].values())
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    out = ROOT/"jobs"/arm
    work = out/"attempts"/attempt
    work.mkdir(parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", NVIDIA_DRIVER_CAPABILITIES="all",
                      SR_SHARD=f"joint_{arm}_{attempt}", ROLLOUT_ATTEMPT=attempt)
    os.environ["LD_LIBRARY_PATH"] = "/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
    finished, errors = set(), {}

    def status(phase, **fields):
        row = dict(arm=arm, phase=phase, updated=now(), attempt=attempt, tasks_done=len(finished),
                   target_tasks=50, target_rollouts=500, errors=errors, **fields)
        write(out/"WORKER_STATUS.json", row)
        print(phase, arm, fields.get("task", ""), len(finished), flush=True)

    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("preflight")
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True)
        assert len(gpu.strip().splitlines()) == 1 and "H100" in gpu, gpu
        (work/"gpu.csv").write_text(gpu)
        if arm in ("full300", "bac75"):
            subprocess.run([str(PYTHON), "-B", str(BASELINES/"prepare.py")], check=True)
            subprocess.run(["bash", str(BASELINES/"runtime_env.sh"), "-c",
                            "import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701; print(torch.cuda.get_device_name(0))"], check=True)
        # Other tasks continue if a simulator process exits. A second pass
        # retries only the tasks that still lack validated receipts.
        for visit in (1, 2):
            for task, rows in cohort["tasks"].items():
                if task in finished:
                    continue
                log = work/f"{task}_{visit}.log"
                status("evaluating", task=task, log=str(log), visit=visit)
                try:
                    validate_scenes(cohort, task)
                    if arm in ("full300", "bac75"):
                        rc = run_baseline(arm, task, attempt + f"_{visit}")
                    else:
                        with log.open("xb") as stream:
                            rc = subprocess.run(["bash", str(ROOT/"routes/run_task.sh"), arm, task,
                                                 attempt + f"_{visit}"], stdout=stream, stderr=subprocess.STDOUT).returncode
                        if rc == 0:
                            check_route(arm, task, rows)
                    if rc:
                        raise RuntimeError(f"task process returned {rc}")
                    finished.add(task)
                    errors.pop(task, None)
                    write(out/"tasks"/f"{task}.json", dict(arm=arm, task=task, verified_scenes=10, updated=now()))
                except Exception as exc:
                    errors[task] = repr(exc)
                    print("TASK_ERROR", task, repr(exc), flush=True)
        status("complete" if len(finished) == 50 else "partial")
        return int(len(finished) != 50)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=ARMS)
    sys.exit(run(ap.parse_args().arm))
