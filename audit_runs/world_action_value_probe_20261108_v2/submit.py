"""Explicit root-only create; default validates/reconciles without submitting."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def call(args):
    environment = {k: v for k, v in os.environ.items()
                   if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    result = subprocess.run([SCO, '--profile', 'loop', *args], env=environment,
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def list_matching(plan):
    raw = call(['acp', 'jobs', 'list', '--workspace-name', plan['workspace'],
                '--display-name', plan['name'], '-o', 'json'])
    jobs = [] if raw.strip() == 'No jobs found' else [row for row in json.loads(raw)
            if row['display_name'] == plan['name']]
    assert len(jobs) <= 1, 'Multiple exact-name matches; inspect without creating'
    return jobs


def verify_manifest():
    manifest = read(ROOT / 'MANIFEST.json')
    for name, digest in manifest['files'].items():
        h = hashlib.sha256()
        with Path(name).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        assert h.hexdigest() == digest, name


def main(create=False, status=False):
    assert not (create and status)
    plan = read(ROOT / 'plan.json')
    assert plan['profile'] == 'loop' and plan['gpus'] == plan['workers'] == 1
    assert plan['retries'] == 0 and plan['max_running_seconds'] == 7200
    jobs_root = ROOT / 'jobs'
    jobs_root.mkdir(exist_ok=True)
    with (jobs_root / 'SUBMIT.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = list_matching(plan)
        if not jobs and not create:
            if not status:
                verify_manifest()
            print(json.dumps(dict(submitted=False, exact_name=plan['name'],
                prior_create_attempt=(jobs_root / 'CREATE_ATTEMPT.json').exists(),
                action='No create requested; preparation/reconciliation only')))
            return
        if not jobs:
            assert not (jobs_root / 'CREATE_ATTEMPT.json').exists(), 'Ambiguous prior create: reconcile, never blindly retry'
            verify_manifest()
            help_text = call(['acp', 'jobs', 'create', '--help'])
            (jobs_root / 'create_help.txt').write_text(help_text)
            for flag in ('--retry-times', '--storage-mount', '--worker-spec', '--worker-nodes'):
                assert flag in help_text, flag
            args = ['acp', 'jobs', 'create', '--workspace-name', plan['workspace'], '--aec2-name', plan['pool'],
                    '--job-name', plan['name'], '--container-image-url', plan['image'], '--training-framework', 'pytorch',
                    '--worker-spec', plan['spec'], '--worker-nodes', '1', '--priority', 'NORMAL', '--quota-type', 'spot',
                    '--enable-fault-tolerance=false', '--retry-times', '0', '--storage-mount', plan['mounts'],
                    '--env', 'NVIDIA_DRIVER_CAPABILITIES:all', '--command', plan['command']]
            dump(jobs_root / 'CREATE_ATTEMPT.json', dict(args=args,
                manifest_sha256=hashlib.sha256((ROOT / 'MANIFEST.json').read_bytes()).hexdigest()))
            (jobs_root / 'create_response.txt').write_text(call(args))
            jobs = list_matching(plan)
            assert len(jobs) == 1, 'Reconcile exact name before any further action'
        name = jobs[0]['name']
        value = json.loads(call(['acp', 'jobs', 'describe', name, '--workspace-name', plan['workspace']]))
        assert len(value['roles']) == 1
        role = value['roles'][0]
        spec = role['resource_spec'][0]
        assert role['total_replicas'] == 1 and spec['name'] == plan['spec']
        assert role['startup_script'] == plan['command'] and role['image_path'] == plan['image']
        assert spec['requests']['nvidia.com/gpu'] == '1' and spec['requests']['cpu'] == '8'
        assert spec['requests']['memory'] == '128'
        assert value['resource_pool']['name'] == plan['pool'] and value['scheduling']['quota_type'] == 'SPOT'
        assert value['fault_tolerance']['backoff_limit'] == 0 and value['lme']['max_retries'] == 0
        fields = ('mount_path', 'subdir', 'type', 'id')
        assert {tuple(m[k] for k in fields) for m in value['mount']} == {
            tuple(m[k] for k in fields) for m in plan['resolved_mounts']}
        dump(jobs_root / 'job_verified.json', value)
        result = dict(job=name, state=value['state'], resource_verified=True,
                      observed_update_time=value.get('update_time'))
        dump(jobs_root / 'STATUS.json', result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--create', action='store_true', help='Explicitly create one authorized run after seal; root agent only')
    parser.add_argument('--status', action='store_true', help='Read-only exact-name reconciliation; no creation')
    args = parser.parse_args()
    main(create=args.create, status=args.status)
