"""Read-only, exact-job SCO inspection and sanitized resolved-setting evidence."""
import json
import os
import subprocess

from common import HERE, read, save, sha


def main():
    plan = read(HERE / 'SUBMISSION_PLAN.json')
    job = read(HERE / 'SUBMISSION_RESULT.json')['job_id']
    assert plan['authorized'] and job == 'pt-gfoemmuj'
    env = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    response = subprocess.run(['/root/.sco/bin/sco', '--profile', plan['profile'], 'acp', 'jobs',
        'describe', job, '--workspace-name', plan['workspace'], '-o', 'json'],
        env=env, check=True, capture_output=True, text=True, timeout=45)
    r = json.loads(response.stdout)
    assert r['name'] == job and r['workspace_name'] == plan['workspace']
    assert r['display_name'] == plan['display_name']
    assert r['resource_pool']['name'] == plan['pool']
    assert r['scheduling']['quota_type'].upper() == plan['quota']
    assert r['scheduling']['priority'].upper() == plan['priority']
    assert len(r['roles']) == 1
    role = r['roles'][0]
    assert role['image_path'] == plan['image'] and role['startup_script'] == plan['command']
    assert role['total_replicas'] == plan['workers'] == 1
    assert len(role['resource_spec']) == 1
    spec = role['resource_spec'][0]
    assert spec['name'] == plan['spec'] and spec['replicas'] == 1
    assert int(spec['limits']['nvidia.com/gpu']) == int(spec['requests']['nvidia.com/gpu']) == plan['gpus'] == 1
    actual_mounts = [{k: m[k] for k in ('id', 'subdir', 'mount_path')} for m in r['mount']]
    assert sorted(actual_mounts, key=lambda m: m['mount_path']) == sorted(plan['mounts'], key=lambda m: m['mount_path'])
    assert all(m['type'] == 'PV_AFS' and m['zone'] == 'cn-sh-01e' for m in r['mount'])
    assert r['fault_tolerance']['backoff_limit'] == r['lme']['max_retries'] == 0
    assert sha(HERE / 'frozen_v1/MANIFEST.json') == plan['harness_manifest_sha256']
    manifest = read(HERE / 'frozen_v1/MANIFEST.json')
    for item in manifest['files']:
        assert sha(HERE / 'frozen_v1' / item['path']) == item['sha256']
    result = dict(job_id=job, job_uid=r['uid'], created_at=r['create_time'],
        start_time=r.get('start_time'), complete_time=r.get('complete_time'), state=r['state'],
        profile=plan['profile'], workspace=plan['workspace'], owner=r['ownership']['user_name'],
        pool=r['resource_pool']['name'], pool_display_name=r['resource_pool']['display_name'],
        quota_type=r['scheduling']['quota_type'], priority=r['scheduling']['priority'],
        workers_requested=1, gpus_per_worker=1, spec=spec['name'],
        cpu=spec['limits']['cpu'], memory_GiB=spec['limits']['memory'],
        image_verified=True, command_verified=True, launcher_timeout_seconds=plan['timeout_seconds'],
        fault_tolerance_backoff_limit=0, lme_max_retries=0, current_retries=r['lme']['current_retries'],
        mounts=[{k: m[k] for k in ('type', 'id', 'subdir', 'mount_path', 'zone')} for m in r['mount']],
        hardware_note='Requested GPU count verified; actual hardware must be checked separately in worker logs/runtime.')
    save(HERE / 'SUBMISSION_VERIFIED.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
