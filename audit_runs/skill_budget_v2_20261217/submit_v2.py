import fcntl
import json
import shlex
import sys
import time
from common import ROOT,START,read,write,sha,SOURCE
sys.path.insert(0,str(ROOT.parent/'skill_budget_calibration_v1'))
from submit import cli,TEMPLATE

def seal():
    files = set(ROOT.glob('*.py'))-{ROOT/'submit_v2.py', ROOT/'report.py'}
    files.update(ROOT/f'{task}.json' for task in START)
    files.update(ROOT/k for k in ('SCHEDULES.json','runtime_env.sh','worker.sh'))
    files.update(SOURCE/'robotwin_root/envs'/f'{task}.py' for task in START)
    files.update(SOURCE/'robotwin_root'/k for k in ('envs/_base_task.py','script/eval_policy.py','policy/fastwam_policy/deploy_policy.py'))
    files.update(ROOT.parent/'action_residual_acs_20261019_v1'/k for k in ('model_io.py','legacy_runtime.py'))
    files.update(p for p in (ROOT.parent/'handover_dose1000_20261216_v1/cache/handover_block_0/torch_extensions').rglob('*') if p.is_file())
    assert len([p for p in files if p.suffix=='.so'])==5
    assert not any(p.name=='lock' for p in files)
    lines="".join(f"{sha(p)}  {p}\n" for p in sorted(files))
    p=ROOT/"CODE.sha256"
    if p.exists():
        assert p.read_text()==lines
    else:
        p.write_text(lines)
    return p

def launch(shard,code):
    name=f"fastwam-skillv2-{shard}-1217"
    args=read(TEMPLATE/"CREATE_ATTEMPT.json")["command"]
    space=args[args.index("--workspace-name")+1]
    def lookup():
        result=cli("list","--workspace-name",space,"--display-name",name,"-o","json")
        return [] if result=="No jobs found" else [r for r in json.loads(result) if r["display_name"]==name]
    verify=shlex.quote(sha(code)+"  "+str(code))
    startup=shlex.join(["bash","-c",f"set -eo pipefail; echo {verify} | sha256sum --quiet -c -; sha256sum --quiet -c {code}; exec bash {ROOT}/worker.sh {shard}"])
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
        for shard in range(4):
            launch(shard,code)
