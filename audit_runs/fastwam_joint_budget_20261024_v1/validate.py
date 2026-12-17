"""CPU/static gates before freezing the jobs. GPU gates remain in the worker."""
import ast
import os
import subprocess
import sys
from job_support import ROOT, dump, read, sha


def main():
    runs = []
    for cmd in ([sys.executable, str(ROOT/'test_joint.py')],
                [sys.executable, '-c', 'import run_experiment; print("IMPORT_OK")'],
                ['bash','-n',str(ROOT/'worker.sh')]):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        runs.append(dict(command=cmd, returncode=proc.returncode,
                         output=proc.stdout+proc.stderr))
        assert proc.returncode == 0, runs[-1]
    for p in ROOT.glob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    from protocol import load_schedule, states
    schedule_dir = ROOT.parent/'action_residual_acs_20261019_v1/attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/schedules'
    skipped = {}
    for percent in (25, 50):
        mask, _ = load_schedule(schedule_dir/f'global_{percent}.json')
        skipped[str(percent)] = sum(map(sum, mask))
    assert skipped == {'25':68, '50':135}, skipped
    from prepare import INPUT
    records = read(INPUT/'inputs.json')
    episodes = {s['episode_index'] for s in records}
    cal_episodes = {s['episode_index'] for s in states('calibration')}
    test_episodes = {s['episode_index'] for s in states('test')}
    assert episodes == test_episodes and not episodes & cal_episodes
    for episode in episodes:
        seq = [s for s in records if s['episode_index']==episode]
        assert [s['sequence_index'] for s in seq] == list(range(len(seq)))
        assert [s['frame_index'] for s in seq] == list(range(0,seq[0]['episode_length'],8))
    dump(ROOT/'LOCAL_VALIDATION.json', dict(passed=True, runs=runs, action_skipped_invocations=skipped,
        held_out_episodes_verified=True, gpu_tests_pending=True,
        code_hashes={p.name:sha(p) for p in ROOT.glob('*.py')}))
    print('LOCAL_VALIDATION_PASS', skipped, flush=True)


if __name__ == '__main__':
    main()
