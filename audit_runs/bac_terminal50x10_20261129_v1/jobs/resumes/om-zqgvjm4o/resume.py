"""Resume the failed terminal BAC worker with its original startup, hardware and output."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[1]
ROOT = JOBS.parent
sys.path.insert(0, str(ROOT))
import submit

prior_id = "om-zqgvjm4o"
space = "share-space-01e"
old_name = "fastwam-bac-terminal-50x10-1129"
name = old_name + "-r1"
now = lambda: datetime.now(timezone.utc).isoformat()


def desc(job_id):
    return json.loads(submit.submitter.cli("describe", job_id, "--workspace-name", space, "-o", "json"))


def configuration(job):
    role, = job["roles"]
    spec, = role["resource_spec"]
    shape = {k: spec[k] for k in ("name", "description", "requests", "limits")}
    return (role["startup_script"], shape, role["image_path"], role["total_replicas"],
            job["scheduling"]["quota_type"], job["resource_pool"]["name"], job["env"], job["fault_tolerance"],
            sorted(tuple(m[k] for k in ("id","type","zone","subdir","mount_path")) for m in job["mount"]))


def resume():
    prior = desc(prior_id)
    assert prior["display_name"] == old_name and prior["state"] == "FAILED"
    assert configuration(prior) == configuration(submit.read(JOBS / "job_verified.json"))
    submit.write(HERE / "PRIOR_JOB.json", prior)
    original = submit.read(JOBS / "CREATE_ATTEMPT.json")
    args = original["command"][:]
    assert args[args.index("--job-name")+1] == old_name
    args[args.index("--job-name")+1] = name
    assert args[args.index("--command")+1] == prior["roles"][0]["startup_script"]
    seal = JOBS / "CODE.sha256"
    assert submit.sha(seal) == original["seal_sha256"]
    for line in seal.read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert submit.sha(Path(path)) == digest, path
    matches = submit.submitter.match(space, name)
    intent = HERE / "CREATE_ATTEMPT.json"
    if not matches:
        assert not intent.exists(), "Reconcile the existing create intent first"
        for row in json.loads(submit.submitter.cli("list", "--workspace-name", space, "--display-name", old_name, "-o", "json")):
            assert row["state"] in {"SUCCEEDED", "FAILED", "STOPPED", "TERMINATED", "DELETED"}, row["name"]
        assert all(k in submit.submitter.cli("create","--help") for k in ("--retry-times","--env","--storage-mount","--worker-spec"))
        # Load the native validator in the worker's own module namespace.
        import subprocess
        before = json.loads(subprocess.check_output([sys.executable, "-B", "-c", """
import json
from common import load_episode, protocol
rows = [(task, scene, r['success']) for task in protocol()['tasks'] for scene in range(10) if (r := load_episode(task,scene)) is not None]
print(json.dumps(rows))
"""], cwd=ROOT, text=True))
        assert 0 < len(before) < 500
        submit.write(HERE / "VALIDATED_BEFORE.json", before)
        submit.write(intent, dict(profile="loop", name=name, workspace=space, created=now(), command=args,
                                  target=500, completed_before=len(before), remaining=500-len(before),
                                  resumes_job=prior_id, seal_sha256=submit.sha(seal)))
        response = submit.submitter.cli(*args)
        (HERE / "CREATE_RESPONSE.txt").write_text(response+"\n")
        for _ in range(12):
            matches = submit.submitter.match(space, name)
            if matches:
                break
            time.sleep(2)
    assert len(matches) == 1 and intent.exists()
    j = desc(matches[0]["name"])
    assert j["display_name"] == name and configuration(j) == configuration(prior)
    assert j["roles"][0]["resource_spec"][0]["requests"]["nvidia.com/gpu"] == "1"
    submit.write(HERE / "job_verified.json", j)
    state = dict(job=j["name"], display_name=name, state=j["state"], checked=now(), resumes_failed_job=prior_id,
                 total=500, remaining_at_submit=submit.read(intent)["remaining"], gpus=1)
    submit.write(HERE / "STATUS.json", state)
    submit.write(JOBS / "RESUMED_JOB.json", state)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    with (HERE / "reconcile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        resume()
