"""Pin Phase A source/data and harness; default plan explicitly prohibits GPU use."""
import argparse
import shutil
from pathlib import Path
from io_utils import read,save,sha,validate_plan

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'prior_guided_compute_20260927_v1'
PARENT=PRIOR/'frozen_v1/source_v1'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorized',action='store_true')
    parser.add_argument('--authorization-text')
    args=parser.parse_args()
    if args.authorized and not args.authorization_text:
        parser.error('--authorized requires the explicit user authorization quote')
    destination=ROOT/('frozen_v1' if args.authorized else 'prepared_v1')
    destination.mkdir(exist_ok=False)
    prior_plan=read(PRIOR/'frozen_v1/RUN_PLAN.json')
    assert sha(PARENT/'SOURCE_MANIFEST.json')==prior_plan['source_manifest_sha256']
    assert sha(PRIOR/'frozen_v1/INPUTS.json')==prior_plan['inputs_sha256']
    review=read(PRIOR/'REVIEW_COMPLETE.json')
    assert review['goal_requirements_complete']
    for name,digest in review['artifacts'].items():
        assert sha(PRIOR/name)==digest,name
    source=destination/'source_v1'
    for row in read(PARENT/'SOURCE_MANIFEST.json')['files']:
        assert sha(PARENT/row['path'])==row['sha256']
        target=source/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PARENT/row['path'],target)
    shutil.copyfile(PARENT/'SOURCE_MANIFEST.json',source/'SOURCE_MANIFEST.json')
    names=['PROTOCOL.md','io_utils.py','definitions.py','mapping.py','sweep_a.py','collect_a.py',
           'run_a.sh','test_definitions.py','test_sampler.py','analyze_a.py','review_a.py',
           'test_analysis_a.py','test_review_a.py','refinement.py','test_refinement.py']
    files=[]
    for name in names:
        shutil.copyfile(ROOT/name,destination/name)
        files.append(dict(path=str(destination/name),sha256=sha(destination/name)))
    for name in ('INPUTS.json','collection_config.yaml'):
        shutil.copyfile(PRIOR/'frozen_v1'/name,destination/name)
        files.append(dict(path=str(destination/name),sha256=sha(destination/name)))
    files.append(dict(path=str(source/'SOURCE_MANIFEST.json'),sha256=sha(source/'SOURCE_MANIFEST.json')))
    plan=dict(phase='A',gpu_authorized=args.authorized,sigma_shift=5.,
        source=str(source),files=files,expected_measured_nfe=77200,expected_warmup_nfe=30,
        assets=str(ROOT.parent/'fixed_n_closed_loop_20260917_assets'),
        output='/data/ckpt/FastWAM/audits/20260928_two_stage_sigma_a_v1',
        resource_scope='one worker / one GPU / computing-cluster-01e / SPOT NORMAL / zero retries / two-hour cap',
        authorization_quote=args.authorization_text if args.authorized else None,
        authorization_scope='Phase A only; one submission; no retries or Phase B',
        authorization_note=('Explicit user authorization received for the declared Phase A attempt'
                            if args.authorized else
                            'Fresh explicit Phase A authorization required; earlier audits do not authorize this job'))
    save(destination/'RUN_PLAN.json',plan)
    validate_plan(destination/'RUN_PLAN.json')
    save(ROOT/('FROZEN_RECORD.json' if args.authorized else 'PREPARATION.json'),dict(
        root=str(destination),plan_sha256=sha(destination/'RUN_PLAN.json'),
        source_manifest_sha256=sha(source/'SOURCE_MANIFEST.json'),gpu_authorized=args.authorized))
    print('PHASE_A_PREPARED',destination,'authorized',args.authorized,flush=True)


if __name__=='__main__':
    main()
