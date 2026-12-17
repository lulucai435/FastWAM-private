"""Pin sources/cohort and freeze the complete runnable harness."""
import hashlib
import shutil
from pathlib import Path
from common import HERE, catalog, save, sha, verify_source


def main():
    source_sha=verify_source()
    cat=catalog()
    save(HERE/'INPUTS.json',cat)
    frozen=HERE/'frozen_v1'
    assert not frozen.exists(), 'Do not mutate an already frozen submission'
    frozen.mkdir()
    files=['core.py','common.py','analyze.py','run.py','run.sh','test_audit.py','INPUTS.json','PROTOCOL.md','REQUEST.md']
    for name in files: shutil.copyfile(HERE/name,frozen/name)
    rows=[dict(path=name,sha256=sha(frozen/name)) for name in sorted(files)]
    save(frozen/'MANIFEST.json',dict(files=rows,content_sha256=hashlib.sha256(__import__('json').dumps(rows,sort_keys=True).encode()).hexdigest(),source_sha256=source_sha))
    # Resource configuration is inherited only from a currently inspected single-GPU job.
    jobs=__import__('json').loads(Path('/tmp/head-audit-jobs.json').read_text())
    ref=next(j for j in jobs if j['display_name']=='fastwam-heldout-task-generalization-0926-v1')
    role=ref['roles'][0]
    plan=dict(authorized=False,profile='loop',workspace=ref['workspace_name'],pool=ref['resource_pool']['name'],
        spec=role['resource_spec'][0]['name'],workers=1,gpus=1,quota='SPOT',priority='NORMAL',
        image=role['image_path'],mounts=[{k:m[k] for k in ('id','subdir','mount_path','type','zone')} for m in ref['mount']],
        display_name='fastwam-action-video-heads-0926-v1',
        command=f'bash {frozen}/run.sh',output=str(HERE/'results_v1'),
        timeout_seconds=14400,kill_grace_seconds=30,retries=0,training_steps=0,environment_steps=0,
        states=108,tasks=12,episodes=36,steps_per_action=10,profile_calls=432,warmup_calls=3,
        max_intervention_calls=576,max_action_nfe=10110,
        harness_manifest_sha256=sha(frozen/'MANIFEST.json'),reference_resource_job=ref['name'],
        runtime_dimensions='Measured in actual worker; no hardcoded layer/head counts',
        completion='Actual profile + stability + conditional interventions + independent scientific verdict review')
    save(HERE/'SUBMISSION_PLAN.json',plan)
    print('Frozen cohort:',cat['plans'],'states;',cat['tasks'],'tasks;',cat['episodes'],'episodes')
    print('Harness SHA256:',plan['harness_manifest_sha256'])

if __name__=='__main__': main()
