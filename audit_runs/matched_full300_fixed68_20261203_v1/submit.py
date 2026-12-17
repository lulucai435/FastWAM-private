import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
cli = "/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco"
template = here.parent/"fixed60_all50_20261203_v1/jobs/fixed60/CREATE_ATTEMPT.json"
args = json.loads(template.read_text())["command"]
space = args[args.index("--workspace-name")+1]
name = "fastwam-matched-full300-fixed68-1203"
env = {k:v for k,v in os.environ.items() if k.lower() not in {"all_proxy","http_proxy","https_proxy"}}

def call(*params):
    return subprocess.check_output([cli,"--profile","loop","acp","jobs",*params],env=env,text=True).strip()

def lookup():
    raw = call("list","--workspace-name",space,"--display-name",name,"-o","json")
    return [] if raw == "No jobs found" else [r for r in json.loads(raw) if r["display_name"] == name]

if __name__ == "__main__":
    matches = lookup()
    if not matches:
        assert "--worker-spec" in call("create","--help")
        files=[here/"bench.py",here/"worker.sh",here.parent/"fixed68_all50_20261202_v1/bank/SCHEDULES.json",
               here.parent/"corrected_budget_frontier_20261108_v1/COHORT.json",
               here.parent/"video_refresh_20261021_v1/video_policy.py"]
        files += [here.parent/"action_residual_acs_20261019_v1"/n for n in ("runtime.py","model_io.py","legacy_runtime.py")]
        seal=here/"CODE.sha256"
        seal.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files))
        args[args.index("--job-name")+1]=name
        args[args.index("--command")+1]=shlex.join(["bash","-c",f"sha256sum --quiet -c {seal} && exec bash {here/'worker.sh'}"])
        print(call(*args), flush=True)
        matches=lookup()
    assert len(matches)==1, matches
    job=json.loads(call("describe",matches[0]["name"],"--workspace-name",space,"-o","json"))
    assert job["display_name"]==name and job["roles"][0]["total_replicas"]==1
    (here/"JOB.json").write_text(json.dumps(job,indent=2)+"\n")
    print(job["name"], job["state"])
