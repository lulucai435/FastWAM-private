"""Submit exactly one explicitly authorized finite diagnostic; verify its resolved config."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
SCO="/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco"


def call(args):
    r=subprocess.run([SCO,"--profile","loop",*args],capture_output=True,text=True,timeout=90)
    if r.returncode:
        raise RuntimeError(f"SCO exit {r.returncode}: {r.stderr[-1500:]}")
    return json.loads(r.stdout)


def main():
    assert not (ROOT/"submission.json").exists(),"Already submitted; inspect saved job first"
    for name,digest in json.loads((ROOT/"manifest.json").read_text())["files"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    p=json.loads((ROOT/"submission_plan.json").read_text())
    obj=call(["acp","jobs","create","--workspace-name",p["workspace"],
        "--aec2-name",p["pool"],"--job-name",p["name"],"--container-image-url",p["image"],
        "--training-framework","pytorch","--worker-spec",p["spec"],"--worker-nodes","1",
        "--priority","NORMAL","--quota-type","spot","--enable-fault-tolerance=false",
        "--retry-times","0","--storage-mount",p["mounts"],
        "--env","NVIDIA_DRIVER_CAPABILITIES:all","--command",p["command"]])
    (ROOT/"submission.json").write_text(json.dumps(obj,indent=2)+"\n")
    jid=obj["name"]
    assert jid.startswith("pt-")
    job=call(["acp","jobs","describe",jid,"--workspace-name",p["workspace"]])
    (ROOT/"job_verified.json").write_text(json.dumps(job,indent=2)+"\n")
    assert job["resource_pool"]["name"]==p["pool"]
    assert job["roles"][0]["startup_script"]==p["command"]
    assert job["roles"][0]["image_path"]==p["image"]
    spec=job["roles"][0]["resource_spec"][0]
    assert spec["name"]==p["spec"] and spec["replicas"]==1
    assert spec["limits"]["nvidia.com/gpu"]=="1"
    assert spec["limits"]["cpu"]=="8" and spec["limits"]["memory"]=="128"
    assert job["scheduling"]["quota_type"]=="SPOT"
    assert job["fault_tolerance"]["backoff_limit"]==0 and job["lme"]["max_retries"]==0
    assert {(m["mount_path"],m["subdir"],m["type"],m["id"]) for m in job["mount"]}=={
        ("/data","/L202500128","PV_AFS","01995896-d54c-7816-90b3-0ce73bce9936"),
        ("/share","/share-folder","PV_AFS","01995896-d54c-7816-90b3-0ce73bce9936")}
    (ROOT/"STATE.md").write_text(f"Submitted **{jid}**, observed state **{job['state']}**.\n"
        "Configuration verified. Runtime/GPU tests and mechanism results pending.\n")
    print(json.dumps(dict(job_id=jid,state=job["state"],configuration_verified=True)))


if __name__=="__main__":
    main()
