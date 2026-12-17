"""Check the sealed pilot's complete paired outcomes after its terminal report error."""
import argparse
import fcntl
from pathlib import Path
import sys

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
from common import cases, episode_path, load_episode, protocol, read, sha, verify, write

JOBS = PILOT / 'jobs'
ERROR = "'NoneType' object is not subscriptable"
ACCESS = "result=analyze();assert result['pending_cases']==0 and result['status']=='complete'"


def is_terminal_report_error(failure):
    trace = failure.get('traceback', '').strip().splitlines()
    frame = f'  File "{PILOT / "runner.py"}", line 59, in main'
    return (failure.get('error') == repr(TypeError(ERROR)) and len(trace) >= 3
            and trace[-3:] == [frame, '    ' + ACCESS, 'TypeError: ' + ERROR])


def reconcile(commit):
    verify()
    spec = protocol()
    assert len(spec['tasks']) == 8 and spec['scenes_per_task'] == 4
    assert spec['arms'] == ['fixed97', 'shared_new', 'task97'] and spec['maximum_rollouts'] == 96
    expected = {}
    episode_hashes = {}
    for task in spec['tasks']:
        for case in cases(task):
            episode = load_episode(task, 'search', case['case_id'])
            if episode is None:
                continue
            key = (task, case['scene_id'])
            arm = case['arm']
            assert arm not in expected.setdefault(key, {})
            expected[key][arm] = {k: episode[k] for k in ('success', 'replans', 'total_layer_calls', 'rollout_wall_s')}
            path = episode_path(task, 'search', case['case_id'])
            episode_hashes[str(path.relative_to(PILOT))] = sha(path)
    full = sum(set(v) == set(spec['arms']) for v in expected.values())
    print(f'Authenticated {len(episode_hashes)}/96 rollouts and {full}/32 scene triples.', flush=True)
    if (len(episode_hashes), len(expected), full) != (96, 32, 32):
        return 2
    summary = PILOT / 'results/RESULTS.json'
    results = read(summary)
    assert results['completed'] == 96 and len(results['rollouts']) == 32
    assert {(r['task'], r['scene']): r['arms'] for r in results['rollouts']} == expected
    receipt = dict(status='complete', rollouts=96, manifest_sha256=sha(PILOT/'MANIFEST.json'),
                   result_sha256=sha(summary))
    complete = JOBS / 'COMPLETE.json'
    if complete.exists():
        assert all(read(complete).get(k) == v for k, v in receipt.items())
        return 0
    failure = JOBS / 'FAILURE.json'
    exit_code = JOBS / 'EXIT_CODE'
    if not (failure.exists() and exit_code.exists() and exit_code.read_text().strip() == '1'
            and is_terminal_report_error(read(failure))):
        print('No matching terminal report failure. Completion remains unset.', flush=True)
        return 3
    if commit:
        write(complete, dict(**receipt, paired_scenes=32, failure_sha256=sha(failure),
                             reconciler_sha256=sha(__file__), episode_sha256=episode_hashes))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--commit', action='store_true')
    commit = parser.parse_args().commit
    if not commit:
        raise SystemExit(reconcile(False))
    with (JOBS / 'queue.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(reconcile(True))
