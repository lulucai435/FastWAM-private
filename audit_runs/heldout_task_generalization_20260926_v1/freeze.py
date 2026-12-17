"""Create a fresh, hash-pinned snapshot and an UNAUTHORIZED resource plan."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

from common import HERE, AUDITS, REFERENCE, LIBERO, read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    check_only = parser.parse_args().check_only
    dest = (Path(tempfile.mkdtemp(prefix='heldout-preflight-')) / 'snapshot') if check_only else HERE / 'frozen_v1'
    dest.mkdir(exist_ok=False)
    names = ['common.py', 'catalog_collection.py', 'extract_features.py', 'analyze.py',
        'preflight.py', 'pipeline.py', 'test_heldout.py', 'prepare_cohort.py', 'freeze.py',
        'COHORT.json', 'tasks.csv', 'PROTOCOL.md', 'run.sh']
    for name in names:
        shutil.copyfile(HERE / name, dest / name)
    copies = {'statistics_reference.py': REFERENCE / 'analysis.py',
        'statistics_independent.py': AUDITS / 'future_kv_reliability_20260925_v1/recheck.py',
        'DEVELOPMENT_SUMMARY.json': AUDITS / 'future_kv_missing36_20260925_v1/FULL_SUMMARY.json'}
    for name, source in copies.items():
        shutil.copyfile(source, dest / name)
    dependencies = [REFERENCE / 'extract.py', REFERENCE / 'prepare.py',
        AUDITS / 'future_kv_missing36_20260925_v1/REVIEW_COMPLETE.json']
    dependencies += sorted(LIBERO.rglob('*.py'))
    save(dest / 'EXTERNAL_FILES.json', [dict(path=str(p), sha256=sha(p)) for p in dependencies])
    names += list(copies) + ['EXTERNAL_FILES.json']
    files = [dict(path=n, sha256=sha(dest / n)) for n in sorted(names)]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    save(dest / 'MANIFEST.json', dict(files=files, content_sha256=digest,
        copied_references={n: str(p) for n, p in copies.items()}))
    print('CPU_VALIDATION_SNAPSHOT', dest, flush=True)
    gates = [[sys.executable, str(dest / 'preflight.py')],
             [sys.executable, str(dest / 'test_heldout.py')], ['bash', '-n', str(dest / 'run.sh')]]
    for command in gates:
        subprocess.run(command, check=True)
    for path in dest.glob('*.py'):
        compile(path.read_text(), str(path), 'exec')
    if check_only:
        print('HELDOUT_CPU_STAGING_PASS', digest, flush=True)
        return
    save(HERE / 'CPU_VALIDATION.json', dict(passed=True, cpu_only=True,
        gpu_runtime_verified=False, verified_at=datetime.now(timezone.utc).isoformat(),
        commands=gates, unit_tests=10, harness_content_sha256=digest,
        harness_manifest_sha256=sha(dest / 'MANIFEST.json')))
    old = read(AUDITS / 'future_kv_missing36_20260925_v1/SUBMISSION_PLAN.json')
    plan = {k: old[k] for k in ('profile', 'workspace', 'pool', 'spec', 'workers', 'gpus', 'quota', 'priority', 'mounts', 'image')}
    plan.update(authorized=False, display_name='fastwam-heldout-task-generalization-0926-v1',
        command=f'bash {dest}/run.sh', output='/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1',
        timeout_seconds=14400, kill_grace_seconds=30, retries=0, tasks=28, episodes=84,
        initial_states_per_task=[0, 1, 2], training_steps=0,
        action_nfe_total='Data-dependent: original rollout N10 plus fixed replay N10 for four seeds per nonterminal state and seed71 per terminal state; three replay warmups.',
        harness_content_sha256=digest, harness_manifest_sha256=sha(dest / 'MANIFEST.json'),
        source_of_resource_settings='Prior verified 01e single-GPU SPOT jobs; recheck before submission')
    save(HERE / 'SUBMISSION_PLAN.json', plan)
    print('HELDOUT_FROZEN_NOT_AUTHORIZED', digest, flush=True)


if __name__ == '__main__':
    main()
