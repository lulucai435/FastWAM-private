"""Create and verify the four independently resumable no-prefix ACS97 shards."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import shlex
import time

from common import ROOT, protocol, read, sha, write
from sco_worker import SHARDS

cli_module = spec_from_file_location('legacy_loop_submit', ROOT.parent / 'full_bac50_sr_20261125_v1/sco_submit.py')
loop = module_from_spec(cli_module)
cli_module.loader.exec_module(loop)
cli = loop.cli

REFERENCE = ROOT.parent / 'sr50x10_20261126_v1/jobs/both/s1/job_verified.json'
SELECTED = ROOT.parent / 'cross_task_dynamic_sr_20261125_v1/jobs/s0/plan.json'
VENV_PYTHON = ROOT.parents[1] / '.venv/bin/python'


def submission(shard, status_only, retry_failed=False):
    cfg = read(SELECTED)
    space = cfg['workspace']
    name = f'fastwam-acs97-noprefix-50x10-s{shard}-20261126'
    shard_dir = ROOT / 'sco_jobs' / f's{shard}'
    shard_dir.mkdir(parents=True, exist_ok=True)

    def matches():
        raw = cli('list', '--workspace-name', space, '--display-name', name, '-o', 'json').strip()
        return [] if raw == 'No jobs found' else [j['name'] for j in json.loads(raw) if j['display_name'] == name]

    with (shard_dir / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        generations = [int(p.parent.name.removeprefix('retry-')) for p in shard_dir.glob('retry-*/CREATE_ATTEMPT.json')]
        generation = max(generations, default=0)
        base_name = name
        local = shard_dir / f'retry-{generation}' if generation else shard_dir
        if generation:
            name = f'{base_name}-r{generation}'
        if retry_failed:
            prior, = matches()
            previous = json.loads(cli('describe', prior, '--workspace-name', space, '-o', 'json'))
            if previous['state'] not in ('FAILED', 'SUSPENDED'):
                raise RuntimeError(f'{prior} is {previous["state"]}, skipping retry')
            family = json.loads(cli('list', '--workspace-name', space, '--display-name', base_name, '-o', 'json'))
            if any(j['state'] not in ('SUCCEEDED', 'FAILED', 'STOPPED', 'SUSPENDED') for j in family):
                raise RuntimeError('A submission for this shard is already active')
            generation += 1
            name = f'{base_name}-r{generation}'
            local = shard_dir / f'retry-{generation}'
            local.mkdir(exist_ok=True)
        ids = matches()
        marker = local / 'CREATE_ATTEMPT.json'
        if not ids and not status_only:
            if marker.is_file():
                raise RuntimeError(f'Unreconciled create attempt for {name}')
            checksum = ROOT / 'sco_jobs/CODE.sha256'
            digest = sha(checksum)
            verify = f'echo {shlex.quote(digest + "  " + str(checksum))} | sha256sum --quiet -c -'
            entry = shlex.join([str(VENV_PYTHON), '-B', '-u', str(ROOT / 'sco_worker.py'), str(shard)])
            script = f'{verify} && sha256sum --quiet -c {shlex.quote(str(checksum))} && exec {entry}'
            startup = shlex.join(['bash', '-c', script])
            args = ['create', '--workspace-name', space, '--aec2-name', cfg['pool'], '--job-name', name,
                    '--container-image-url', cfg['image'], '--training-framework', 'pytorch',
                    '--worker-spec', cfg['spec'], '--worker-nodes', '1', '--priority', 'NORMAL',
                    '--quota-type', 'spot', '--enable-fault-tolerance=true', '--retry-times', '2',
                    '--storage-mount', cfg['mounts'], '--env', 'NVIDIA_DRIVER_CAPABILITIES:all',
                    '--command', startup]
            write(marker, dict(name=name, command=args, startup=startup, digest=digest))
            response = cli(*args)
            (local / 'create_response.txt').write_text(response)
            for _ in range(12):
                ids = matches()
                if ids:
                    break
                time.sleep(2)
        if len(ids) != 1 or not marker.is_file():
            raise RuntimeError(f'Expected one matching job for {name}, found {ids}')
        job = json.loads(cli('describe', ids[0], '--workspace-name', space, '-o', 'json'))
        role, = job['roles']
        spec, = role['resource_spec']
        assert job['display_name'] == name and role['startup_script'] == read(marker)['startup']
        assert role['total_replicas'] == 1 and spec['requests']['nvidia.com/gpu'] == '1'
        assert spec['name'] == cfg['spec'] and role['image_path'] == cfg['image']
        assert job['resource_pool']['name'] == cfg['pool'] and job['scheduling']['quota_type'] == 'SPOT'
        assert {x['key']: x['value'] for x in job['env']}['NVIDIA_DRIVER_CAPABILITIES'] == 'all'
        fields = ('type','id','subdir','mount_path','zone')
        def mounts(record):
            return {tuple(entry[k] for k in fields) for entry in record['mount']}
        assert mounts(read(REFERENCE)) == mounts(job)
        tasks = protocol()['tasks'][shard::SHARDS]
        write(local / 'job_verified.json', job)
        status = dict(id=ids[0], name=name, state=job['state'], workspace=space, shard=shard,
                      tasks=tasks, rollouts=20*len(tasks), observed=datetime.now(timezone.utc).isoformat())
        write(local / 'STATUS.json', status)
        write(shard_dir / 'ACTIVE.json', status)
        print(ids[0], job['state'], name, status['rollouts'], flush=True)


def freeze():
    manifest = ROOT / 'MANIFEST.json'
    pinned = {ROOT / path: digest for path, digest in read(manifest)['files'].items()}
    files = set(pinned)
    files.update([manifest, ROOT / 'sco_worker.py'])
    assert all(sha(path) == digest for path, digest in pinned.items())
    assert len(protocol()['tasks']) == 50 and protocol()['scenes_per_task'] == 10
    assert protocol()['arms'] == ['shared50', 'task97']
    sums = ''.join(f'{sha(path)}  {path}\n' for path in sorted(files))
    output = ROOT / 'sco_jobs/CODE.sha256'
    output.parent.mkdir(exist_ok=True)
    if output.exists() and output.read_text() != sums:
        raise RuntimeError('Previously sealed files have changed')
    if not output.exists():
        output.write_text(sums)
    print('FROZEN', hashlib.sha256(sums.encode()).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--shard', type=int, choices=range(SHARDS))
    parser.add_argument('--retry-failed', action='store_true')
    options = parser.parse_args()
    if options.retry_failed and (options.shard is None or options.status or options.freeze):
        parser.error('--retry-failed requires a single --shard and no other mode')
    if options.freeze:
        freeze()
    else:
        for index in (range(SHARDS) if options.shard is None else [options.shard]):
            submission(index, options.status, options.retry_failed)
