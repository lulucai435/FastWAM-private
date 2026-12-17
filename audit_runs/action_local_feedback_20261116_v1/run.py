"""Sequential short physical replays with immutable, explicitly selected inputs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'action_quality_gate_20261115_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def seal():
    path = ROOT / 'MANIFEST.json'
    if path.exists():
        manifest = read(path)
    else:
        files = dict(read(PARENT / 'MANIFEST.json')['files'])
        for file, digest in read(ROOT / 'SOURCE_CASES.json')['source_files'].items():
            if file in files and files[file] != digest:
                raise RuntimeError(('Conflicting pinned input', file))
            files[file] = digest
        names = ['PROTOCOL.json', 'SOURCE_CASES.json', 'DATA_AUDIT_ZH.md',
                 'AUDIT_RECOMMENDATIONS.json', 'collect.py', 'replay_support.py',
                 'telemetry.py', 'test_replay.py', 'test_telemetry.py',
                 'RUNNER_DESIGN_ZH.md', 'TELEMETRY_DESIGN_ZH.md', 'runtime_env.sh', 'run.py', 'launch_local.py']
        extra = [PARENT / 'MANIFEST.json', ROOT/'jobs/ENVIRONMENT.json',
                 ROOT.parents[1]/'data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh']
        for file in [ROOT / n for n in names] + extra:
            files[str(file)] = sha(file)
        manifest = dict(stage='three_state_local_physical_feedback', files=files,
                        parent_manifest_sha256=sha(PARENT / 'MANIFEST.json'),
                        short_replays=9, new_wam_inferences=0, frozen_unix=time.time())
    for file, digest in manifest['files'].items():
        if sha(file) != digest:
            raise RuntimeError(('Frozen dependency changed', file))
    if not path.exists():
        write(path, manifest)
    print('LOCAL_FEEDBACK_MANIFEST_VERIFIED', len(manifest['files']), sha(path), flush=True)


def terminate_child(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    seal()
    jobs = ROOT / 'jobs'
    jobs.mkdir(exist_ok=True)
    with (jobs / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (jobs / 'COMPLETE.json').exists():
            print('ALREADY_COMPLETE', flush=True)
            return
        analysis_manifest = read(ROOT/'ANALYSIS_MANIFEST.json')
        for file, digest in analysis_manifest['files'].items():
            if sha(file) != digest:
                raise RuntimeError(('Frozen analysis dependency changed', file))
        p = read(ROOT / 'PROTOCOL.json')
        rows = read(ROOT / 'SOURCE_CASES.json')['rows']
        assert len(rows) == 3
        started = time.monotonic()
        completed = []
        for row in rows:
            for run_id in p['runs_per_state']:
                arm = 'high' if run_id.startswith('high') else 'low'
                out = ROOT / 'runs' / row['state_id'] / run_id
                done = out / 'COMPLETE.json'
                if done.exists():
                    completed.append(str(done))
                    continue
                if (out / 'RUNNING.json').exists() or (out / 'FAILURE.json').exists():
                    archive = ROOT / 'failed_attempts' / row['state_id'] / f'{run_id}_{time.time_ns()}'
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    out.rename(archive)
                out.mkdir(parents=True, exist_ok=True)
                log = out / 'worker.log'
                command = [sys.executable, '-B', '-u', str(ROOT / 'collect.py'),
                           '--cases', str(ROOT / 'SOURCE_CASES.json'),
                           '--state-id', row['state_id'], '--arm', arm, '--output', str(out)]
                write(jobs / 'PROGRESS.json', dict(stage='replaying', state_id=row['state_id'],
                      run_id=run_id, completed=len(completed), total=9, log=str(log),
                      manifest_sha256=sha(ROOT / 'MANIFEST.json')))
                print('LOCAL_REPLAY_START', row['state_id'], run_id, flush=True)
                with log.open('a') as stream:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                    try:
                        code = process.wait(timeout=p['case_timeout_seconds'])
                    finally:
                        terminate_child(process)
                if code != 0 or not done.exists():
                    raise RuntimeError(('Replay failed', row['state_id'], run_id, code, str(log)))
                completed.append(str(done))
                print('LOCAL_REPLAY_COMPLETE', len(completed), row['state_id'], run_id, flush=True)
                if time.monotonic() - started > p['pilot_timeout_seconds']:
                    raise TimeoutError('Pilot exceeded predeclared timeout')
        collection = dict(status='local_feedback_collection_complete',
              short_replays=len(completed), new_rollouts=0, new_wam_inferences=0,
              manifest_sha256=sha(ROOT / 'MANIFEST.json'),
              receipts={path: sha(path) for path in completed},
              wall_seconds=time.monotonic()-started)
        write(jobs / 'COLLECTION_COMPLETE.json', collection)
        write(jobs / 'PROGRESS.json', dict(stage='descriptive_analysis', completed=len(completed), total=9))
        if not (ROOT/'ANALYSIS_MANIFEST.json').exists():
            raise RuntimeError('Analysis must be sealed before candidate collection')
        subprocess.run([sys.executable, '-B', str(ROOT/'analyze.py')],
                       cwd=ROOT, check=True, timeout=900)
        result = read(ROOT/'results/RESULTS.json')
        write(jobs / 'COMPLETE.json', dict(collection, status='local_feedback_complete',
              analysis_manifest_sha256=sha(ROOT/'ANALYSIS_MANIFEST.json'),
              results_sha256=sha(ROOT/'results/RESULTS.json'),
              matched_reproducible_states=result['matched_reproducible_states'],
              quality_labels_created=result['created_quality_labels'],
              report=str(ROOT/'results/REPORT_ZH.md')))
        write(jobs / 'PROGRESS.json', dict(stage='complete', completed=len(completed), total=9))
        pointer = ROOT.parent/'rescue_signal_CURRENT.json'
        current = read(pointer)
        if current.get('root') == str(ROOT):
            for entry in current['iterations']:
                if entry['root'] == ROOT.name:
                    entry['status'] = 'complete'
            current.update(status='local_physical_feedback_complete', updated_unix=time.time(),
                primary_report=str(ROOT/'results/REPORT_ZH.md'),
                execution_receipt=str(jobs/'COMPLETE.json'),
                independent_validation='Nine short physical replays analyzed; no new rollout SR or trained scorer',
                next_probe='Interpret observed local events before defining quality supervision; not launched')
            write(pointer, current)
        print('LOCAL_FEEDBACK_ANALYSIS_COMPLETE', result['matched_reproducible_states'], flush=True)


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise RuntimeError(f'Worker received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.seal_only:
            seal()
        else:
            main()
    except BaseException as error:
        write(ROOT / 'jobs/FAILURE.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise
