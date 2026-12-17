"""Freeze only an offline recovery; does not submit a resource."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from common import HERE, read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    check_only = parser.parse_args().check_only
    original = HERE / 'frozen_v1'
    raw = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1')
    assert not (raw / 'features/FEATURES_COMPLETE.json').exists()
    assert not list((raw / 'features').glob('state*.pt'))
    assert not (raw / 'features/COUNTS.json').exists()
    runtime = read(raw / 'runtime.json')
    assert [(r['stage'], r['state']) for r in runtime['stages']] == [
        ('collection', 'SUCCEEDED'), ('catalog', 'SUCCEEDED'), ('features', 'FAILED')]
    dest = (Path(tempfile.mkdtemp(prefix='heldout-replay-check-')) / 'snapshot') if check_only else HERE / 'frozen_v2'
    dest.mkdir(exist_ok=False)
    for item in read(original / 'MANIFEST.json')['files']:
        assert sha(original / item['path']) == item['sha256']
        shutil.copyfile(original / item['path'], dest / item['path'])
    changed = ['common.py', 'extract_features.py', 'test_heldout.py', 'replay_pipeline.py',
               'validate_replay.py', 'run_replay.sh', 'REPLAY_PROTOCOL.md', 'freeze_replay.py']
    for name in changed:
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(raw / 'INPUTS.json', dest / 'REPLAY_INPUTS.json')
    files = [raw / name for name in ('INPUTS.json', 'runtime.json', 'collection/manager_config.yaml',
        'features.log', 'catalog.log')]
    save(dest / 'REPLAY_PROVENANCE.json', dict(original_job='pt-ygmo479i', original_output=str(raw),
        inputs_sha256=sha(raw / 'INPUTS.json'), collection_config=str(raw / 'collection/manager_config.yaml'),
        original_files=[dict(path=str(p), sha256=sha(p)) for p in files],
        states=856, transitions=772, episodes=84, measured_calls=3172, total_action_nfe=31750,
        environment_steps=0, training_steps=0))
    entries = [dict(path=p.name, sha256=sha(p)) for p in sorted(dest.iterdir()) if p.is_file()]
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    save(dest / 'MANIFEST.json', dict(files=entries, content_sha256=digest,
        original_harness_sha256=sha(original / 'MANIFEST.json'), correction='Pin non-inference output_dir; offline-only replay'))
    print('REPLAY_VALIDATING', dest, flush=True)
    commands = [[sys.executable, str(dest / name)] for name in
                ('preflight.py', 'validate_replay.py', 'test_heldout.py')]
    commands += [['bash', '-n', str(dest / 'run_replay.sh')]]
    for command in commands:
        subprocess.run(command, check=True)
    for path in dest.glob('*.py'):
        compile(path.read_text(), str(path), 'exec')
    if check_only:
        print('REPLAY_CPU_STAGING_PASS', digest, flush=True)
        return
    save(HERE / 'CPU_VALIDATION_REPLAY_V2.json', dict(passed=True, cpu_only=True, unit_tests=11,
        verified_at=datetime.now(timezone.utc).isoformat(), commands=commands,
        original_labels_rechecked=772, original_episodes_verified=84,
        harness_content_sha256=digest, harness_manifest_sha256=sha(dest / 'MANIFEST.json'),
        gpu_runtime_verified=False))
    plan = read(HERE / 'SUBMISSION_PLAN.json')
    plan.update(authorized=False, display_name='fastwam-heldout-task-replay-0926-v2',
        command=f'bash {dest}/run_replay.sh',
        output='/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_replay_v2',
        mode='offline_replay_only', original_job='pt-ygmo479i',
        states=856, transitions=772, measured_calls=3172, warmup_calls=3, action_nfe_total=31750,
        environment_steps=0, harness_content_sha256=digest, harness_manifest_sha256=sha(dest / 'MANIFEST.json'))
    save(HERE / 'SUBMISSION_PLAN_REPLAY_V2.json', plan)
    print('REPLAY_FROZEN_NOT_AUTHORIZED', digest, flush=True)


if __name__ == '__main__':
    main()
