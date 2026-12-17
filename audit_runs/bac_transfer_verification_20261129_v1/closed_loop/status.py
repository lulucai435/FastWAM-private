"""Verify job identity and requested allocations even while the worker is pending."""
from submit import JOBS, NAME, TEMPLATE, now, read, submitter, write
import json

plan = read(JOBS/"CREATE_ATTEMPT.json")
space = plan["workspace"]
matches = submitter.match(space, NAME)
assert len(matches) == 1
job = json.loads(submitter.cli("describe",matches[0]["name"],"--workspace-name",space,"-o","json"))
template = read(TEMPLATE/"job_verified.json")
args = plan["command"]
role, = job["roles"]
assert role["startup_script"] == args[args.index("--command")+1] and job["display_name"] == NAME
old_role, = template["roles"]
assert role["total_replicas"] == 1 and role["image_path"] == old_role["image_path"]
spec, = role["resource_spec"]
ref, = old_role["resource_spec"]
assert spec["name"] == ref["name"] and spec["requests"] == ref["requests"] and spec["limits"] == ref["limits"]
assert spec["requests"]["nvidia.com/gpu"] == "1"
assert job["resource_pool"]["name"] == template["resource_pool"]["name"]
assert job["scheduling"]["quota_type"] == "SPOT" and job["fault_tolerance"] == template["fault_tolerance"]
for key in ("type","id","subdir","mount_path","zone"):
    assert [m[key] for m in job["mount"]] == [m[key] for m in template["mount"]]
assert job["env"] == template["env"]
write(JOBS/"job_verified.json",job)
status=dict(job=job["name"],state=job["state"],display_name=NAME,checked=now(),target_paired_scenes=24,
            new_rollouts=48,requested_gpus=1,allocated_replicas=spec["replicas"])
write(JOBS/"STATUS.json",status)
print(status)
