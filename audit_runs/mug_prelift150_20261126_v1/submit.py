"""Submit once and reconcile the actual ACP resource with the frozen study plan."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--attempt", choices=["retry01", "retry02", "retry03"])
attempt = parser.parse_args().attempt
JOB = ROOT/"job"/(attempt or ".")
plan = json.loads((JOB/"plan.json").read_text())
parent = ROOT.parent/"phase_budget_closed_loop_20261125_v1"
sys.path.insert(0,str(parent))
from submit import call, matching
from common import write

cmd = ["acp","jobs","create","--workspace-name",plan["workspace"],"--aec2-name",plan["pool"],
       "--job-name",plan["name"],"--container-image-url",plan["image"],"--training-framework","pytorch",
       "--worker-spec",plan["spec"],"--worker-nodes","1","--priority","NORMAL","--quota-type","spot",
       "--enable-fault-tolerance=false","--retry-times","0","--storage-mount",plan["mounts"],
       "--env","NVIDIA_DRIVER_CAPABILITIES:all","--command",plan["command"]]
if __name__ == "__main__":
    subprocess.run(["sha256sum","--quiet","-c","manifest.sha256"],cwd=ROOT,check=True)
    jobs = matching(plan)
    if not jobs:
        help_text = call(["acp","jobs","create","--help"])
        assert all(a in help_text for a in ["--storage-mount","--worker-spec","--retry-times"])
        with (JOB/"create_attempt.json").open("x") as f:
            json.dump(cmd,f,indent=2)
        (JOB/"create_response.txt").write_text(call(cmd))
        import time
        for _ in range(10):
            jobs=matching(plan)
            if jobs: break
            time.sleep(2)
    assert len(jobs)==1, "Reconcile the submitted job before retrying"
    job_id=jobs[0]["name"]
    info=json.loads(call(["acp","jobs","describe",job_id,"--workspace-name",plan["workspace"],"-o","json"]))
    write(JOB/"resolved.json",info)
    role,=info["roles"]; res,=role["resource_spec"]
    assert info["display_name"]==plan["name"] and info["resource_pool"]["name"]==plan["pool"]
    assert role["total_replicas"]==1 and res["name"]==plan["spec"] and res["requests"]["nvidia.com/gpu"]=="1"
    assert role["startup_script"]==plan["command"] and role["image_path"]==plan["image"]
    assert info["scheduling"]["quota_type"]=="SPOT"
    template=json.loads((parent/"jobs/RESOURCE_TEMPLATE.json").read_text())
    fields=("mount_path","subdir","type","id","zone")
    assert {tuple(x[k] for k in fields) for x in info["mount"]}=={tuple(x[k] for k in fields) for x in template["mount"]}
    print(job_id,info["state"],plan["spec"],flush=True)
