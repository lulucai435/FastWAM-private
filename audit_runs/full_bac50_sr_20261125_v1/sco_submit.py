"""Submit or reconcile one single-GPU complete-BAC job on the existing SCO workspace."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'jobs/sco_01/submission'
TEMPLATE = ROOT.parent / 'cross_task_dynamic_sr_20261125_v1/jobs/s0'
NAME = 'fastwam-bac75-all50-20261126'
CLI = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'


def read(path):
    return json.loads(path.read_text())


def write(name, data):
    path = OUT / name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def cli(*args):
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    return subprocess.run([CLI, '--profile', 'loop', 'acp', 'jobs', *args],
                          env=env, check=True, capture_output=True, text=True, timeout=90).stdout


def matching(workspace):
    raw = cli('list', '--workspace-name', workspace, '--display-name', NAME, '-o', 'json').strip()
    return [] if raw == 'No jobs found' else [r for r in json.loads(raw) if r['display_name'] == NAME]


def seal_sources():
    files = {ROOT / name for name in ('sco_worker.sh', 'run_calibration.sh', 'CALIBRATION_PROTOCOL.json',
                                      'calibration/collect.py', 'bac_workload.py', 'closed_loop/PROTOCOL.json',
                                      'closed_loop/CASES.json')}
    files.update((ROOT / 'closed_loop').glob('*.py'))
    files.update((ROOT / 'closed_loop').glob('*.sh'))
    files.update(ROOT.glob('sco_*.py'))
    lines = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in sorted(files)]
    path = OUT / 'CODE.sha256'
    if path.exists():
        assert path.read_text() == ''.join(lines), 'Submission source differs from recorded version'
    else:
        path.write_text(''.join(lines))
    return path


def submit_or_check(status_only):
    sample = read(TEMPLATE/'plan.json')
    workspace = sample['workspace']
    found = matching(workspace)
    marker = OUT / 'CREATE_ATTEMPT.json'
    if not found and not status_only:
        if marker.exists():
            raise RuntimeError('Create already attempted. Reconcile with --status before another submission.')
        help_text = cli('create', '--help')
        assert all(flag in help_text for flag in ('--env','--storage-mount','--retry-times','--worker-spec'))
        code = seal_sources()
        check = 'sha256sum --quiet -c ' + shlex.quote(str(code))
        worker = 'exec timeout --signal=TERM --kill-after=60s 86400 bash ' + shlex.quote(str(ROOT/'sco_worker.sh')) + ' sco_01'
        cmd = f'bash -c {shlex.quote(check + " && " + worker)}'
        args = ['create', '--workspace-name',workspace, '--aec2-name',sample['pool'], '--job-name',NAME,
                '--container-image-url',sample['image'], '--training-framework','pytorch', '--worker-spec',sample['spec'],
                '--worker-nodes','1', '--priority','NORMAL', '--quota-type','spot', '--enable-fault-tolerance=false',
                '--retry-times','0', '--storage-mount',sample['mounts'], '--env','NVIDIA_DRIVER_CAPABILITIES:all',
                '--command',cmd]
        write(marker.name,dict(display_name=NAME, scope='50-task calibration and 100 paired bac75 rollouts',
                               workspace=workspace, arguments=args, startup_command=cmd,
                               code_sha256=hashlib.sha256(code.read_bytes()).hexdigest()))
        response = cli(*args)
        (OUT/'create_response.txt').write_text(response)
        for _ in range(10):
            found = matching(workspace)
            if found:
                break
            time.sleep(2)
    if len(found) != 1 or not marker.is_file():
        raise RuntimeError(f'No unique submission to reconcile: found {len(found)}, marker={marker.exists()}')
    job = json.loads(cli('describe',found[0]['name'],'--workspace-name',workspace,'-o','json'))
    role, = job['roles']
    spec, = role['resource_spec']
    assert role['total_replicas'] == 1 and spec['requests']['nvidia.com/gpu'] == '1'
    assert spec['name'] == sample['spec'] and role['image_path'] == sample['image']
    assert job['resource_pool']['name'] == sample['pool'] and job['scheduling']['quota_type'] == 'SPOT'
    assert role['startup_script'] == read(marker)['startup_command'] and job['display_name'] == NAME
    expected_mounts = read(TEMPLATE/'job_verified.json')['mount']
    fields = ('id','subdir','mount_path','zone')
    mounts = lambda items: {tuple(m[k] for k in fields) for m in items}
    assert mounts(job['mount']) == mounts(expected_mounts)
    assert {e['key']:e['value'] for e in job['env']}['NVIDIA_DRIVER_CAPABILITIES'] == 'all'
    write('job_verified.json', job)
    status = dict(job=job['name'], display_name=NAME, state=job['state'], workspace=workspace, gpu_count=1,
                  scoring_arm='bac75', observed=dt.datetime.now().astimezone().isoformat(timespec='seconds'))
    write('STATUS.json',status)
    print(json.dumps(status),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--status',action='store_true')
    mode = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        submit_or_check(mode.status)
