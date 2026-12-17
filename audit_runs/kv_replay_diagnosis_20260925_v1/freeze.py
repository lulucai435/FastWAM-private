"""Freeze diagnostic code and exact inputs; prepare an unauthorized plan only."""
import hashlib
import json
import shutil

from diagnostic_helpers import HERE, PREVIOUS, RAW, read, save, sha


def main():
    cat = read(PREVIOUS / 'INPUTS.json')
    params = dict(states=cat['states'][:2], production_source_sha256=cat['production_source_sha256'],
                  reference_config_sha256=sha(RAW / 'config.yaml'), reference_runtime_sha256=sha(RAW / 'runtime.json'),
                  reference_record_sha256={str(s): sha(RAW / f'state{s:04d}.json') for s in (0, 1)},
                  cases=[dict(order=o, replicate=r) for r in (0, 1) for o in ('recovery', 'historical')],
                  joint_prefills_total=44, action_nfe_total=560, environment_steps=0)
    save(HERE / 'PARAMETERS.json', params)
    dest = HERE / 'frozen_v1'
    dest.mkdir(exist_ok=False)
    names = ['DIAGNOSIS_PLAN.md', 'diagnostic_helpers.py', 'preflight_diag.py', 'case_worker.py',
             'run.sh', 'test_helpers.py', 'PARAMETERS.json']
    for name in names:
        shutil.copyfile(HERE / name, dest / name)
    files = [dict(path=name, sha256=sha(dest / name)) for name in names]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    save(dest / 'MANIFEST.json', dict(files=files, content_sha256=digest))
    old_plan = read(HERE.parent / 'future_kv_specificity_20260925_v1/SUBMISSION_PLAN.json')
    keys = ('profile', 'workspace', 'pool', 'spec', 'workers', 'gpus', 'quota', 'priority', 'mounts', 'image')
    plan = {k: old_plan[k] for k in keys}
    plan.update(authorized=False, display_name='fastwam-kv-replay-diagnosis-0925-v1',
                command=f'bash {dest}/run.sh', timeout_seconds=3600, retries=0,
                output='/data/ckpt/FastWAM/audits/20260925_kv_replay_diagnosis_v1',
                harness_content_sha256=digest, harness_manifest_sha256=sha(dest / 'MANIFEST.json'),
                unique_frozen_states=2, isolated_processes=4, joint_prefills_total=44,
                action_nfe_total=560, environment_steps=0, training_steps=0,
                source_of_resource_settings='Verified prior job pt-gfoemmuj; recheck before submission')
    save(HERE / 'SUBMISSION_PLAN.json', plan)
    print(json.dumps(dict(frozen=str(dest), content_sha256=digest, authorized=False)))


if __name__ == '__main__':
    main()
