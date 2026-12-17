import fcntl
import json
import shlex
import sys
import time
from common import ROOT,START,read,write,sha,SOURCE
sys.path.insert(0,str(ROOT.parent/'skill_budget_calibration_v1'))
from submit import cli,TEMPLATE

def seal():
    files = set(ROOT.glob("*.py"))- {ROOT/"submit.py",ROOT/"report.py"}
    files.update(ROOT/k for k in ("worker.sh","runtime_env.sh","SCHEDULES.json","handover_mic.json","handover_block.json"))
    files.update(SOURCE/"robotwin_root"/s for s in ("script/eval_policy.py","policy/fastwam_policy/deploy_policy.py",
                 "envs/handover_mic.py","envs/handover_block.py"))
    files.update(ROOT.parent/"action_residual_acs_20261019_v1"/s for s in ("legacy_runtime.py","model_io.py"))
    lines="".join(f"{sha(p)}  {p}\n" for p in sorted(files))
    p=ROOT/"CODE.sha256"
    if p.exists():
        assert p.read_text()==lines
    else:
        p.write_text(lines)
    return p

def launch(task,shard,code):
    name=f"fastwam-dose-{task[9:]}-{shard}-1216"
    args=read(TEMPLATE/"CREATE_ATTEMPT.json")["command"]
    space=args[args.index("--workspace-name")+1]
    def lookup():
        result=cli("list","--workspace-name",space,"--display-name",name,"-o","json")
        return [] if result=="No jobs found" else [r for r in json.loads(result) if r["display_name"]==name]
    verify=shlex.quote(sha(code)+"  "+str(code))
    startup=shlex.join(["bash","-c",f"set -eo pipefail; echo {verify} | sha256sum --quiet -c -; sha256sum --quiet -c {code}; exec bash {ROOT}/worker.sh {task} {shard}"])
    jobs=lookup()
    if not jobs:
        assert not (ROOT/"jobs"/(name+".json")).exists()
        args[args.index("--job-name")+1]=name
        args[args.index("--command")+1]=startup
        print(cli(*args),flush=True)
        for _ in range(12):
            jobs=lookup()
            if jobs:
                break
            time.sleep(2)
    assert len(jobs)==1
    job=json.loads(cli("describe",jobs[0]["name"],"--workspace-name",space,"-o","json"))
    ref=read(TEMPLATE/"job_verified.json")
    role,=job["roles"]
    assert role["startup_script"]==startup and role["total_replicas"]==1
    assert role["image_path"]==ref["roles"][0]["image_path"]
    assert role["resource_spec"][0]["requests"]["nvidia.com/gpu"]=="1"
    assert job["scheduling"]["quota_type"]=="SPOT"
    assert job["resource_pool"]["name"]==ref["resource_pool"]["name"]
    def mounts(job):
        return {(m["id"],m["subdir"],m["mount_path"]) for m in job["mount"]}
    assert mounts(job)==mounts(ref)
    write(ROOT/"jobs"/(name+".json"),job)
    print(name,job["name"],job["state"],flush=True)

if __name__=="__main__":
    with (ROOT/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert "--worker-spec" in cli("create","--help")
        code=seal()
        for task in START:
            for shard in (0,1):
                launch(task,shard,code)
