"""Submit once and verify the exact authorized finite dynamic-budget diagnostic."""
import argparse
import json
import os
import subprocess
from experiment_io import ROOT, read, write as dump
from seal import verify

SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def call(args):
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    result = subprocess.run([SCO, '--profile', 'loop', *args], env=env,
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def matching(plan):
    raw = call(['acp', 'jobs', 'list', '--workspace-name', plan['workspace'],
                '--display-name', plan['name'], '-o', 'json'])
    return [] if raw.strip() == 'No jobs found' else [j for j in json.loads(raw) if j['display_name'] == plan['name']]


def inspect(plan, job):
    value = json.loads(call(['acp', 'jobs', 'describe', job, '--workspace-name', plan['workspace']]))
    role = value['roles'][0]
    spec = role['resource_spec'][0]
    assert len(value['roles']) == 1 and role['total_replicas'] == 1
    assert spec['name'] == plan['spec']
    assert spec['requests']['nvidia.com/gpu'] == '1'
    assert spec['requests']['cpu'] == '8' and spec['requests']['memory'] == '128'
    assert role['startup_script'] == plan['command'] and role['image_path'] == plan['image']
    assert value['resource_pool']['name'] == plan['pool']
    assert value['scheduling']['quota_type'] == 'SPOT'
    assert value['fault_tolerance']['backoff_limit'] == 0 and value['lme']['max_retries'] == 0
    expected = {(m['mount_path'], m['subdir'], m['type'], m['id'])
                for m in read(ROOT / 'jobs/RESOURCE_TEMPLATE.json')['mount']}
    actual = {(m['mount_path'], m['subdir'], m['type'], m['id']) for m in value['mount']}
    assert actual == expected
    dump(ROOT / 'jobs/job_verified.json', value)
    dump(ROOT / 'CURRENT_ATTEMPT.json', dict(job=job, state=value['state'], resource_verified=True,
                                           observed_update_time=value.get('update_time')))
    print(json.dumps(dict(job=job, state=value['state'], resource_verified=True)))


def main(status=False):
    plan = read(ROOT / 'jobs/plan.json')
    if status:
        jobs = matching(plan)
        assert len(jobs) == 1, 'Expected exactly one matching job'
        inspect(plan, jobs[0]['name'])
        return
    verify()
    assert not (ROOT / 'jobs/CREATE_ATTEMPT.json').exists(), 'Already attempted: reconcile rather than duplicate'
    assert not matching(plan), 'Matching job already exists'
    args = ['acp', 'jobs', 'create', '--workspace-name', plan['workspace'], '--aec2-name', plan['pool'],
            '--job-name', plan['name'], '--container-image-url', plan['image'], '--training-framework', 'pytorch',
            '--worker-spec', plan['spec'], '--worker-nodes', '1', '--priority', 'NORMAL', '--quota-type', 'spot',
            '--enable-fault-tolerance=false', '--retry-times', '0', '--storage-mount', plan['mounts'],
            '--env', 'NVIDIA_DRIVER_CAPABILITIES:all', '--command', plan['command']]
    dump(ROOT / 'jobs/CREATE_ATTEMPT.json', dict(args=args))
    response = call(args)
    (ROOT / 'jobs/create_response.txt').write_text(response)
    jobs = matching(plan)
    assert len(jobs) == 1, 'Reconcile exact job name; do not blindly retry'
    dump(ROOT / 'jobs/submission.json', jobs[0])
    inspect(plan, jobs[0]['name'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', action='store_true')
    main(parser.parse_args().status)
