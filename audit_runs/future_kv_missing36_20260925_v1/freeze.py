"""Freeze a new targeted supplement without changing prior snapshots or outputs."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
SPECIFICITY = HERE.parent / 'future_kv_specificity_20260925_v1'
sys.path.insert(0, str(SPECIFICITY / 'frozen_v1'))
from common import RAW, read, save, sha


def main():
    dest = HERE / 'frozen_v1'
    dest.mkdir(exist_ok=False)
    original = read(SPECIFICITY / 'cpu_v1/RECOVERY_INPUTS.json')
    selection = dict(missing=original['missing'], controls=[], exact_replay_gate=False,
                     reference_config_sha256=sha(RAW / 'config.yaml'))
    save(dest / 'MISSING_INPUTS.json', selection)
    names = ['PROTOCOL.md', 'validate_missing.py', 'extract_missing.py', 'run.sh', 'test_missing.py']
    for name in names:
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(SPECIFICITY / 'frozen_v1/common.py', dest / 'common.py')
    files = [dict(path=n, sha256=sha(dest / n)) for n in names + ['common.py', 'MISSING_INPUTS.json']]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    save(dest / 'MANIFEST.json', dict(files=files, content_sha256=digest))
    old = read(SPECIFICITY / 'SUBMISSION_PLAN.json')
    plan = {k: old[k] for k in ('profile', 'workspace', 'pool', 'spec', 'workers', 'gpus', 'quota', 'priority', 'mounts', 'image')}
    plan.update(authorized=False, display_name='fastwam-kv-missing36-0925-v1', command=f'bash {dest}/run.sh',
        output='/data/ckpt/FastWAM/audits/20260925_future_kv_missing36_v1', timeout_seconds=3600,
        retries=0, recovered_states=36, overlap_controls=0, exact_replay_gate=False,
        measured_joint_prefills=36, warmup_joint_prefills=3, action_nfe_total=390,
        environment_steps=0, training_steps=0, harness_content_sha256=digest,
        harness_manifest_sha256=sha(dest / 'MANIFEST.json'),
        source_of_resource_settings='Prior verified 01e single-GPU SPOT jobs; recheck before submission')
    save(HERE / 'SUBMISSION_PLAN.json', plan)
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
