"""Single finite microbenchmark; reconcile an ambiguous create, never duplicate."""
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


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def call(args):
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    result = subprocess.run([SCO, '--profile', 'loop', *args], env=env,
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def main(status_only=False):
    plan = read(ROOT/'plan.json'); jobs_root = ROOT/'jobs'; jobs_root.mkdir(exist_ok=True)
    with (jobs_root/'SUBMIT.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = call(['acp', 'jobs', 'list', '--workspace-name', plan['workspace'],
                    '--display-name', plan['name'], '-o', 'json'])
        jobs = [] if raw.strip() == 'No jobs found' else [j for j in json.loads(raw) if j['display_name'] == plan['name']]
        assert len(jobs) <= 1, 'Multiple matching jobs; inspect without creating'
        if not jobs:
            assert not status_only, 'No submitted job'
            assert not (jobs_root/'CREATE_ATTEMPT.json').exists(), 'Reconcile prior create; never retry blindly'
            for path, digest in read(ROOT/'MANIFEST.json')['files'].items():
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
            help_text = call(['acp', 'jobs', 'create', '--help'])
            (jobs_root/'create_help.txt').write_text(help_text)
            args = ['acp','jobs','create','--workspace-name',plan['workspace'],'--aec2-name',plan['pool'],
                    '--job-name',plan['name'],'--container-image-url',plan['image'],'--training-framework','pytorch',
                    '--worker-spec',plan['spec'],'--worker-nodes','1','--priority','NORMAL','--quota-type','spot',
                    '--enable-fault-tolerance=false','--retry-times','0','--storage-mount',plan['mounts'],
                    '--env','NVIDIA_DRIVER_CAPABILITIES:all','--command',plan['command']]
            write(jobs_root/'CREATE_ATTEMPT.json', dict(args=args))
            (jobs_root/'create_response.txt').write_text(call(args))
            raw = call(['acp','jobs','list','--workspace-name',plan['workspace'],'--display-name',plan['name'],'-o','json'])
            jobs = [j for j in json.loads(raw) if j['display_name'] == plan['name']]
            assert len(jobs) == 1, 'Reconcile the exact name before any further action'
        job = jobs[0]['name']
        value = json.loads(call(['acp','jobs','describe',job,'--workspace-name',plan['workspace']]))
        assert len(value['roles']) == 1
        role = value['roles'][0]; spec = role['resource_spec'][0]
        assert role['total_replicas'] == 1 and spec['name'] == plan['spec']
        assert role['startup_script'] == plan['command'] and role['image_path'] == plan['image']
        assert spec['requests']['nvidia.com/gpu'] == '1'
        assert spec['requests']['cpu'] == '8' and spec['requests']['memory'] == '128'
        assert value['resource_pool']['name'] == plan['pool'] and value['scheduling']['quota_type'] == 'SPOT'
        assert value['fault_tolerance']['backoff_limit'] == 0 and value['lme']['max_retries'] == 0
        fields = ('mount_path','subdir','type','id')
        assert {tuple(m[k] for k in fields) for m in value['mount']} == {tuple(m[k] for k in fields) for m in plan['resolved_mounts']}
        write(jobs_root/'job_verified.json', value)
        status = dict(job=job,state=value['state'],resource_verified=True,observed_update_time=value.get('update_time'))
        write(jobs_root/'STATUS.json',status)
        print(json.dumps(status),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--status',action='store_true')
    main(parser.parse_args().status)
