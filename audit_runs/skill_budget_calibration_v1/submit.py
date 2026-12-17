"""Submit the single-GPU calibration followed by its frozen paired evaluation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from schedule_bank import BANKS, TABLE, schedules

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
NAME = "fastwam-skill-budget-calib-paired-1215"
CLI = "/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco"
TEMPLATE = AUDIT / "fixed60_all50_20261203_v1/jobs/fixed60"


def cli(*args):
    env = {k:v for k,v in os.environ.items() if k.lower() not in {"http_proxy","https_proxy","all_proxy"}}
    return subprocess.check_output([CLI,"--profile","loop","acp","jobs",*args], env=env,
                                   text=True, timeout=120).strip()


def main():
    schedules()
    assert (ROOT/"DEMO_COHORT.json").is_file()
    args = json.loads((TEMPLATE/"CREATE_ATTEMPT.json").read_text())["command"]
    space = args[args.index("--workspace-name")+1]
    def matches():
        reply = cli("list","--workspace-name",space,"--display-name",NAME,"-o","json")
        return [] if reply == "No jobs found" else [j for j in json.loads(reply) if j["display_name"] == NAME]
    jobs = matches()
    seal = ROOT/"JOB_INPUTS.sha256"
    if not jobs:
        assert "--storage-mount" in cli("create","--help")
        files = set(ROOT.glob("*.py")) | set(ROOT.glob("*.sh")) | set((ROOT/"routes").glob("*.py"))
        files.update([ROOT/"routes/runtime_env.sh", ROOT/"DEMO_COHORT.json", TABLE, *BANKS.values(),
                      AUDIT/"task_terminal97_all50_20261125_v1/inputs/calibration/INPUTS.json",
                      AUDIT/"task_terminal97_all50_20261125_v1/COHORT.json",
                      AUDIT/"fixed60_all50_20261203_v1/routes/runtime_no_coverage.py",
                      AUDIT/"gripper_dynamic500_20261204_v1/routes/runner.py",
                      AUDIT/"gripper_dynamic500_20261204_v1/routes/eval_joint.py",
                      AUDIT/"gripper_dynamic500_20261204_v1/BASELINES.json",
                      AUDIT/"bac50_10scenes_20261126_v1/eval_paired.py"])
        files.update(AUDIT/"action_residual_acs_20261019_v1"/s for s in
                     ["model_io.py","legacy_runtime.py","BASE_EXECUTION_MANIFEST.json"])
        seal.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files)))
        verify = f"echo {shlex.quote(hashlib.sha256(seal.read_bytes()).hexdigest()+'  '+str(seal))} | sha256sum --quiet -c -"
        command = f"set -eo pipefail; {verify}; sha256sum --quiet -c {seal}; exec bash {ROOT/'pipeline.sh'}"
        args[args.index("--job-name")+1] = NAME
        args[args.index("--command")+1] = shlex.join(["bash","-c",command])
        print(cli(*args),flush=True)
        for _ in range(12):
            jobs = matches()
            if jobs:
                break
            time.sleep(2)
    assert len(jobs) == 1
    j = json.loads(cli("describe",jobs[0]["name"],"--workspace-name",space,"-o","json"))
    ref = json.loads((TEMPLATE/"job_verified.json").read_text())
    role, = j["roles"]
    assert role["total_replicas"] == 1 and role["resource_spec"][0]["requests"]["nvidia.com/gpu"]=="1"
    assert str(ROOT/"pipeline.sh") in role["startup_script"] and hashlib.sha256(seal.read_bytes()).hexdigest() in role["startup_script"]
    assert role["image_path"]==ref["roles"][0]["image_path"] and j["scheduling"]["quota_type"]=="SPOT"
    assert [(m["id"],m["subdir"],m["mount_path"]) for m in j["mount"]]==[(m["id"],m["subdir"],m["mount_path"]) for m in ref["mount"]]
    (ROOT/"JOB.json").write_text(json.dumps(j,indent=2)+"\n")
    print(j["name"],j["state"],flush=True)


if __name__ == "__main__":
    with (ROOT/"submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
