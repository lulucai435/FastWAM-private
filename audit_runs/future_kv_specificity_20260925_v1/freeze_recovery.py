"""Create a new immutable recovery snapshot and a NOT-authorized submission plan."""
import hashlib
import json
import shutil

from common import HERE, PREVIOUS, read, save, sha


def main():
    dest = HERE / 'frozen_v1'
    dest.mkdir(exist_ok=False)
    names = ['PROTOCOL.md', 'common.py', 'validate_recovery.py', 'recover_current.py',
             'run_recovery.sh', 'test_controls.py']
    for name in names:
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(HERE / 'cpu_v1/RECOVERY_INPUTS.json', dest / 'RECOVERY_INPUTS.json')
    files = [dict(path=n, sha256=sha(dest / n)) for n in names + ['RECOVERY_INPUTS.json']]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    save(dest / 'MANIFEST.json', dict(files=files, content_sha256=digest))
    previous = read(PREVIOUS / 'SUBMISSION_PLAN.json')
    keep = ('profile', 'workspace', 'pool', 'spec', 'workers', 'gpus', 'quota', 'priority', 'mounts', 'image',
            'production_source_sha256', 'inputs_sha256')
    plan = {k: previous[k] for k in keep}
    plan.update(authorized=False, source_of_resource_settings='Previously verified job pt-c4qgw3xw; recheck before submit',
                display_name='fastwam-future-kv-specificity-recovery-0925-v1',
                command=f'bash {dest}/run_recovery.sh', timeout_seconds=3600, retries=0,
                output='/data/ckpt/FastWAM/audits/20260925_future_kv_specificity_recovery_v1',
                recovered_states=36, exact_overlap_controls=12, measured_joint_prefills=48,
                measured_action_nfe=480, warmup_joint_prefills=3, warmup_action_nfe=30,
                environment_steps=0, training_steps=0, harness_content_sha256=digest,
                harness_manifest_sha256=sha(dest / 'MANIFEST.json'))
    save(HERE / 'SUBMISSION_PLAN.json', plan)
    print(json.dumps(dict(frozen=str(dest), content_sha256=digest, authorized=False)))


if __name__ == '__main__':
    main()
