"""Resume the four ACS97 comparison shards using the previous verified SCO configuration."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import time

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
BEFORE = AUDITS / 'acs50_10scenes_20261126_v1'
AFTER = AUDITS / 'acs50_noprefix_10scenes_20261126_v1'
BASELINE = AUDITS / 'sr50x10_20261126_v1/jobs/both'
SOURCE = importlib.util.spec_from_file_location('sco_api', AUDITS / 'full_bac50_sr_20261125_v1/sco_submit.py')
api = importlib.util.module_from_spec(SOURCE)
SOURCE.loader.exec_module(api)
cli = api.cli
JOBS = ROOT / 'jobs'
PYTHON = AUDITS.parent / '.venv/bin/python'
TERMINAL = {'FAILED', 'STOPPED', 'SUCCEEDED'}


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    paths = {ROOT/'worker.py', ROOT/'press_resume.sh'}
    paths.update(ROOT.glob('press*.py'))
    for root in (BEFORE, AFTER):
        manifest = root/'MANIFEST.json'
        paths.add(manifest)
        for path, expected in read(manifest)['files'].items():
            file = root/path
            assert digest(file) == expected, file
            paths.add(file)
        cfg = read(root/'PROTOCOL.json')
        assert len(set(cfg['tasks'])) == 50 and cfg['scenes_per_task'] == 10
        assert cfg['arms'] == ['shared50', 'task97']
    assert digest(BEFORE/'CASES.json') == digest(AFTER/'CASES.json')
    lines = ''.join(f'{digest(p)}  {p}\n' for p in sorted(paths))
    JOBS.mkdir(exist_ok=True)
    out = JOBS/'CODE.sha256'
    if out.is_file():
        assert out.read_text() == lines, 'Sealed worker or input has changed'
    else:
        out.write_text(lines)
    print('Verified manifests and worker', digest(out), flush=True)


def lookup(workspace, prefix):
    raw = cli('list', '--workspace-name', workspace, '--display-name', prefix, '-o', 'json').strip()
    return [] if raw == 'No jobs found' else json.loads(raw)


def run(shard, status_only):
    out = JOBS / f's{shard}'
    out.mkdir(parents=True, exist_ok=True)
    source = read(BASELINE/f's{shard}'/'CREATE_ATTEMPT.json')
    args = source['command'].copy()
    space = args[args.index('--workspace-name') + 1]
    name = f'fastwam-acs97-resume-50x10-s{shard}-20261128'
    study = 'both' if shard < 2 else 'prefix3'
    code = JOBS/'CODE.sha256'
    startup = shlex.join(['bash', '-c', ' && '.join([
        'set -o pipefail',
        f'echo {shlex.quote(digest(code) + "  " + str(code))} | sha256sum --quiet -c -',
        f'sha256sum --quiet -c {shlex.quote(str(code))}',
        'exec ' + shlex.join([str(PYTHON), '-B', '-u', str(ROOT/'worker.py'),
                              '--study', study, '--shard', str(shard)])])])
    args[args.index('--job-name')+1] = name
    args[args.index('--command')+1] = startup
    assert args[0] == 'create'
    with (out/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = [j for j in lookup(space, name) if j['display_name'] == name]
        marker = out/'CREATE_ATTEMPT.json'
        if not found and not status_only:
            if marker.exists():
                raise RuntimeError(f'Unreconciled create for {name}')
            previous = [f'fastwam-50x10-both-s{shard}-']
            if study == 'both':
                previous.append(f'fastwam-acs97-noprefix-50x10-s{shard}-')
            for family in previous:
                records = lookup(space, family)
                assert records and all(j['state'] in TERMINAL for j in records), (family, records)
            write(marker, dict(study=study, shard=shard, name=name, command=args, digest=digest(code)))
            response = cli(*args)
            (out/'create_response.txt').write_text(response)
            for _ in range(12):
                found = [j for j in lookup(space, name) if j['display_name'] == name]
                if found:
                    break
                time.sleep(2)
        if len(found) != 1 or not marker.exists():
            raise RuntimeError(f'Could not reconcile {name}')
        job = json.loads(cli('describe', found[0]['name'], '--workspace-name', space, '-o', 'json'))
        original = read(BASELINE/f's{shard}'/'job_verified.json')
        role, = job['roles']
        assert role['startup_script'] == startup and role['total_replicas'] == 1
        assert role['resource_spec'][0]['requests']['nvidia.com/gpu'] == '1'
        assert role['resource_spec'][0]['name'] == original['roles'][0]['resource_spec'][0]['name']
        assert role['image_path'] == original['roles'][0]['image_path']
        assert job['resource_pool']['name'] == original['resource_pool']['name']
        assert job['scheduling']['quota_type'] == 'SPOT'
        assert job['fault_tolerance']['backoff_limit'] == original['fault_tolerance']['backoff_limit']
        assert {e['key']:e['value'] for e in job['env']}['NVIDIA_DRIVER_CAPABILITIES'] == 'all'
        def mounts(j):
            return {tuple(m[k] for k in ('type','id','subdir','mount_path','zone')) for m in j['mount']}
        assert mounts(original) == mounts(job)
        write(out/'job_verified.json', job)
        record = dict(id=job['name'], name=name, state=job['state'], shard=shard,
                      study=study, checked=datetime.now(timezone.utc).isoformat())
        write(out/'STATUS.json', record)
        print(record['id'], record['state'], name, study, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--shard', choices=range(4), type=int)
    options = parser.parse_args()
    if options.freeze:
        freeze()
    else:
        for index in range(4) if options.shard is None else [options.shard]:
            run(index, options.status)
