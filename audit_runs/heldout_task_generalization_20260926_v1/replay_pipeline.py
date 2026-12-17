"""Replay only the 84 completed episodes. Never instantiate a LIBERO environment."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from common import HERE, FEATURE_SOURCE, REFERENCE, read, save, sha
from preflight import verify
from validate_replay import verify_collected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    root = parser.parse_args().output
    verify()
    pinned = verify_collected()
    root.mkdir(exist_ok=False)
    shutil.copyfile(HERE / 'REPLAY_INPUTS.json', root / 'INPUTS.json')
    env = os.environ.copy()
    env['PYTHONPATH'] = ':'.join(map(str, [HERE, REFERENCE, FEATURE_SOURCE,
        FEATURE_SOURCE / 'src', FEATURE_SOURCE / 'experiments/libero',
        Path('/data/code/FastWAM/third_party/LIBERO')]))
    env['LIBERO_CONFIG_PATH'] = str(FEATURE_SOURCE / 'configs/libero_runtime')
    runtime = dict(mode='offline_replay_only', original_job='pt-ygmo479i',
        inputs_sha256=sha(root / 'INPUTS.json'), manifest_sha256=sha(HERE / 'MANIFEST.json'),
        original_collection=pinned['original_output'], environment_steps=0, training_steps=0, stages=[])
    save(root / 'runtime.json', runtime)
    for name, args in [('features', ['--collection-config', pinned['collection_config']]), ('analysis', [])]:
        script = 'extract_features.py' if name == 'features' else 'analyze.py'
        command = [sys.executable, str(HERE / script), '--output', str(root), *args]
        row = dict(stage=name, started_at=time.time(), command=command, state='RUNNING')
        runtime['stages'].append(row)
        save(root / 'runtime.json', runtime)
        print('HELDOUT_REPLAY_STAGE_START', name, flush=True)
        with (root / (name + '.log')).open('x') as stream:
            result = subprocess.run(command, cwd=FEATURE_SOURCE, env=env,
                stdout=stream, stderr=subprocess.STDOUT)
        row.update(returncode=result.returncode, seconds=time.time() - row['started_at'],
                   state='SUCCEEDED' if result.returncode == 0 else 'FAILED')
        save(root / 'runtime.json', runtime)
        result.check_returncode()
        print('HELDOUT_REPLAY_STAGE_COMPLETE', name, flush=True)
    save(root / 'PIPELINE_COMPLETE.json', dict(episodes=84, tasks=28, states=856,
        transitions=772, environment_steps=0, training_steps=0, stages=runtime['stages'],
        runtime_sha256=sha(root / 'runtime.json'), inputs_sha256=sha(root / 'INPUTS.json'),
        features_manifest_sha256=sha(root / 'features/FEATURES_COMPLETE.json'),
        summary_sha256=sha(root / 'SUMMARY.json'), scientific_review_complete=False))
    print('HELDOUT_REPLAY_PIPELINE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
