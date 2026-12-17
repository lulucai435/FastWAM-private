"""Seal, submit and verify one single-GPU SCO job for each requested arm."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from worker import ARMS, BASELINES, PYTHON, ROOT, now, read, sha, write


TEMPLATE = ROOT.parent/"sr50x10_20261126_v1/jobs/both/s0"
CLI = "/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco"
NAME = "fastwam-shared50x10-{}-1202"


def cli(*args):
    env = {k:v for k,v in os.environ.items() if k.lower() not in ("http_proxy","https_proxy","all_proxy")}
    result = subprocess.run([CLI, "--profile", "loop", "acp", "jobs", *args], env=env,
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def seal(arm):
    files = {ROOT/"COHORT.json", ROOT/"worker.py", ROOT/"summary.py", ROOT/"coverage.json"}
    if arm in ("full300","bac75"):
        files.add(BASELINES/"MANIFEST.json")
        for path, digest in read(BASELINES/"MANIFEST.json")["files"].items():
            assert sha(Path(path)) == digest, path
            files.add(Path(path))
    else:
        files.update((ROOT/"bank").glob("*.json"))
        files.update((ROOT/"routes").glob("*.py"))
        files.update((ROOT/"routes").glob("*.sh"))
        files.add(BASELINES/"eval_paired.py")
        src = ROOT.parent/"acs50_10scenes_20261126_v1"
        files.update(src/name for name in ("cohort.py","native_recovery.py","CASES.json","PROTOCOL.json",
                                          "MANIFEST.json","robotwin_root/script/eval_policy.py",
                                          "robotwin_root/policy/fastwam_policy/deploy_policy.py"))
        if arm == "stage_budget":
            files.update((ROOT/"stage").rglob("*.py"))
        assert (ROOT/"routes/run_task.sh") in files
        assert (ROOT/"bank/SCHEDULES.json") in files
        if arm == "stage_budget":
            assert (ROOT/"stage/joint_stage.py") in files
        if arm in ("shared97","task97","fixed68"):
            files.update((ROOT/"reuse"/arm).glob("*/*.json"))
            files.add(ROOT/"prepare.py")
        original = ROOT.parent/"acs50_noprefix_10scenes_20261126_v1/SCHEDULES.json"
        files.add(original)
    lines = "".join(f"{sha(p)}  {p}\n" for p in sorted(files))
    code = ROOT/"jobs"/arm/"CODE.sha256"
    if code.exists():
        assert code.read_text() == lines, f"Sealed inputs changed for {arm}"
    else:
        code.write_text(lines)
    return code


def match(space, name):
    raw = cli("list","--workspace-name",space,"--display-name",name,"-o","json")
    return [] if raw == "No jobs found" else [r for r in json.loads(raw) if r["display_name"] == name]


def reconcile(arm, status_only, resume_after=None):
    original = ROOT/"jobs"/arm
    folder = original if resume_after is None else original/"resumes"/resume_after
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        args = read(TEMPLATE/"CREATE_ATTEMPT.json")["command"]
        space = args[args.index("--workspace-name")+1]
        name = NAME.format(arm.replace("_", "-"))
        if resume_after is not None:
            prior = json.loads(cli("describe",resume_after,"--workspace-name",space,"-o","json"))
            assert prior["display_name"] == name and prior["state"] == "FAILED"
            assert prior["roles"][0]["startup_script"] == read(original/"job_verified.json")["roles"][0]["startup_script"]
            name += "-r1"
        matches = match(space, name)
        plan = folder/"CREATE_ATTEMPT.json"
        if not matches and not status_only:
            if plan.exists():
                raise RuntimeError(f"Unreconciled prior create for {name}")
            help_text = cli("create","--help")
            assert all(k in help_text for k in ("--retry-times","--env","--storage-mount","--worker-spec"))
            code = seal(arm)
            startup = shlex.join(["bash","-c"," && ".join([
                "set -o pipefail",
                "export NVIDIA_DRIVER_CAPABILITIES=all",
                "export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}",
                "echo " + shlex.quote(sha(code) + "  " + str(code)) + " | sha256sum --quiet -c -",
                "sha256sum --quiet -c " + shlex.quote(str(code)),
                "exec " + shlex.join([str(PYTHON),"-B","-u",str(ROOT/"worker.py"),arm])])])
            args[args.index("--command")+1] = startup
            args[args.index("--job-name")+1] = name
            write(plan,dict(arm=arm,name=name,workspace=space,command=args,source_sha256=sha(code),
                            created=now(),profile="loop",target_rollouts=500))
            response = cli(*args)
            (folder/"create_response.txt").write_text(response+"\n")
            for _ in range(12):
                matches = match(space,name)
                if matches: break
                time.sleep(2)
        if len(matches) != 1 or not plan.is_file():
            raise RuntimeError(f"Expected one identifiable submitted {name}, found {len(matches)}")
        expected_args = read(plan)["command"]
        j = json.loads(cli("describe",matches[0]["name"],"--workspace-name",space,"-o","json"))
        template = read(TEMPLATE/"job_verified.json")
        role, = j["roles"]
        assert role["startup_script"] == expected_args[expected_args.index("--command")+1]
        spec, = role["resource_spec"]
        assert role["total_replicas"] == 1 and spec["requests"]["nvidia.com/gpu"] == "1"
        assert spec["name"] == template["roles"][0]["resource_spec"][0]["name"]
        assert role["image_path"] == template["roles"][0]["image_path"]
        assert j["scheduling"]["quota_type"] == "SPOT" and j["resource_pool"]["name"] == template["resource_pool"]["name"]
        assert j["fault_tolerance"]["backoff_limit"] == template["fault_tolerance"]["backoff_limit"]
        mount = lambda v: {tuple(m[k] for k in ("type","id","subdir","mount_path","zone")) for m in v["mount"]}
        assert mount(j) == mount(template)
        assert {e["key"]:e["value"] for e in j["env"]}["NVIDIA_DRIVER_CAPABILITIES"] == "all"
        write(folder/"job_verified.json",j)
        state = dict(arm=arm,job=j["name"],display_name=name,state=j["state"],checked=now(),gpu_count=1,rollouts=500)
        if resume_after is not None:
            state["resumes_failed_job"] = resume_after
            write(original/"RESUMED_JOB.json",state)
        write(folder/"STATUS.json",state)
        print(arm,j["name"],j["state"],flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", choices=ARMS, nargs="+")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--resume-after", help="Resume one failed original job on the same sealed inputs and outputs")
    options = ap.parse_args()
    if options.resume_after is not None and len(options.arms) != 1:
        ap.error("--resume-after requires exactly one arm")
    for arm in options.arms:
        reconcile(arm,options.status,options.resume_after)
