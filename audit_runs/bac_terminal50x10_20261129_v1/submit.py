"""Launch the isolated 500-scene terminal BAC evaluation using the validated BAC single-GPU template."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parent
JOINT = ROOT.parent/"acs50_joint_20261129_v1"
sys.path.insert(0,str(JOINT))
spec=importlib.util.spec_from_file_location("joint_submit",JOINT/"submit.py")
submitter=importlib.util.module_from_spec(spec)
spec.loader.exec_module(submitter)
from worker import read,write,now,sha

TEMPLATE=JOINT/"jobs/bac75"
NAME="fastwam-bac-terminal-50x10-1129"
JOBS=ROOT/"jobs"
JOBS.mkdir(exist_ok=True)


def run(status):
    base=read(TEMPLATE/"CREATE_ATTEMPT.json")
    space=base["workspace"]
    found=submitter.match(space,NAME)
    receipt=JOBS/"CREATE_ATTEMPT.json"
    if not found:
        assert not status and not receipt.exists()
        assert "--storage-mount" in submitter.cli("create","--help")
        args=list(base["command"])
        manifest=ROOT/"MANIFEST.json"
        seal=JOBS/"CODE.sha256"
        deps=set(Path(p) for p in read(manifest)["files"])
        deps.add(manifest)
        seal.write_text("".join(f"{sha(p)}  {p}\n" for p in sorted(deps)))
        startup=shlex.join(["bash","-c",f"set -o pipefail && echo '{sha(seal)}  {seal}' | sha256sum --quiet -c - && sha256sum --quiet -c {seal} && exec /data/code/FastWAM/.venv/bin/python -B -u {ROOT}/worker.py"])
        args[args.index("--job-name")+1]=NAME
        args[args.index("--command")+1]=startup
        write(receipt,dict(profile="loop",name=NAME,workspace=space,created=now(),command=args,
                           target_paired_scenes=500,new_rollouts=500-len(read(ROOT/"PILOT_REUSE.json")),seal_sha256=sha(seal)))
        (JOBS/"CREATE_RESPONSE.txt").write_text(submitter.cli(*args)+"\n")
        for _ in range(10):
            found=submitter.match(space,NAME)
            if found: break
            time.sleep(2)
    assert len(found)==1 and receipt.exists()
    job=json.loads(submitter.cli("describe",found[0]["name"],"--workspace-name",space,"-o","json"))
    expected=read(TEMPLATE/"job_verified.json")
    args=read(receipt)["command"]
    role,=job["roles"]
    assert role["startup_script"]==args[args.index("--command")+1]
    assert role["image_path"]==expected["roles"][0]["image_path"]
    assert role["resource_spec"]==expected["roles"][0]["resource_spec"] and role["total_replicas"]==1
    assert role["resource_spec"][0]["requests"]["nvidia.com/gpu"]=="1"
    assert job["resource_pool"]["name"]==expected["resource_pool"]["name"] and job["scheduling"]["quota_type"]=="SPOT"
    mount=lambda j:{tuple(m[k] for k in ("id","subdir","mount_path","type","zone")) for m in j["mount"]}
    assert mount(job)==mount(expected) and job["fault_tolerance"]["backoff_limit"]==expected["fault_tolerance"]["backoff_limit"]
    write(JOBS/"job_verified.json",job)
    info=dict(job=job["name"],state=job["state"],display_name=NAME,checked=now(),target_paired_scenes=500,new_rollouts=500-len(read(ROOT/"PILOT_REUSE.json")),gpus=1)
    write(JOBS/"STATUS.json",info)
    print(info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--status",action="store_true")
    with (JOBS/"submission.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(parser.parse_args().status)
