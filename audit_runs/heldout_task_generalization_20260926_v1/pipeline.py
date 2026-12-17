"""One finite authorized job: original-policy collection then fixed-feature replay."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from common import HERE, COLLECTION_SOURCE, FEATURE_SOURCE, REFERENCE, ASSETS, module, save, sha
from preflight import verify


def collection_command(output):
    old = module('original_collection_pipeline', COLLECTION_SOURCE / 'experiments/libero/run_future_prior_pipeline.py')
    command = old.manager_command(COLLECTION_SOURCE, ASSETS, output, 'full')
    return [f'MULTIRUN.task_file={HERE / "tasks.csv"}' if s.startswith('MULTIRUN.task_file=') else s for s in command]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cohort = verify()
    root = args.output
    root.mkdir(exist_ok=False)
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'H100' in torch.cuda.get_device_name(0)
    old = module('original_asset_constants', COLLECTION_SOURCE / 'experiments/libero/run_future_prior_pipeline.py')
    for name, expected in old.ASSETS.items():
        assert sha(ASSETS / name) == expected
    runtime = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        cohort_sha256=sha(HERE / 'COHORT.json'), manifest_sha256=sha(HERE / 'MANIFEST.json'),
        expected_episodes=84, expected_tasks=28, stages=[], training_steps=0)
    save(root / 'runtime.json', runtime)

    def stage(name, command, source):
        env = os.environ.copy()
        env['PYTHONPATH'] = ':'.join(map(str, [HERE, REFERENCE, source, source / 'src',
            source / 'experiments/libero', Path('/data/code/FastWAM/third_party/LIBERO')]))
        env['LIBERO_CONFIG_PATH'] = str(source / 'configs/libero_runtime')
        row = dict(stage=name, started_at=time.time(), command=command, state='RUNNING')
        runtime['stages'].append(row)
        save(root / 'runtime.json', runtime)
        print('HELDOUT_STAGE_START', name, flush=True)
        with (root / (name + '.log')).open('x') as log:
            result = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        row.update(returncode=result.returncode, seconds=time.time() - row['started_at'],
                   state='SUCCEEDED' if result.returncode == 0 else 'FAILED')
        save(root / 'runtime.json', runtime)
        result.check_returncode()
        print('HELDOUT_STAGE_COMPLETE', name, flush=True)

    stage('collection', collection_command(root), COLLECTION_SOURCE)
    stage('catalog', [sys.executable, str(HERE / 'catalog_collection.py'), '--output', str(root)], COLLECTION_SOURCE)
    stage('features', [sys.executable, str(HERE / 'extract_features.py'), '--output', str(root)], FEATURE_SOURCE)
    stage('analysis', [sys.executable, str(HERE / 'analyze.py'), '--output', str(root)], FEATURE_SOURCE)
    save(root / 'PIPELINE_COMPLETE.json', dict(episodes=84, tasks=28, stages=runtime['stages'],
        runtime_sha256=sha(root / 'runtime.json'), inputs_sha256=sha(root / 'INPUTS.json'),
        features_manifest_sha256=sha(root / 'features/FEATURES_COMPLETE.json'),
        summary_sha256=sha(root / 'SUMMARY.json'), scientific_review_complete=False))
    print('HELDOUT_PIPELINE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
