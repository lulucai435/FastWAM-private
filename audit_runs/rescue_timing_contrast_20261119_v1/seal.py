"""Freeze the timing grid and offline signal predictions before new outcomes."""
from common import ROOT,protocol,cases,read,write,sha,source_for_spec

def main():
    assert not (ROOT/'MANIFEST.json').exists(),'Do not reseal a started experiment'
    assert (ROOT/'FROZEN_PREDICTIONS.json').is_file(),'Parent must freeze predictions first'
    declared=read(ROOT/'CASES.json');files={}
    assert sum(len(cases(t)) for t in protocol()['tasks'])==declared['expected_new_count']==27
    assert len(declared['existing_interventions'])==8
    for source_name in sorted({s['source_root'] for s in declared['scenes']}):
        prior=ROOT.parent/source_name
        for path,digest in read(prior/'MANIFEST.json')['files'].items():
            assert sha(path)==digest,path
            assert path not in files or files[path]==digest,path
            files[path]=digest
        files[str(prior/'MANIFEST.json')]=sha(prior/'MANIFEST.json')
        for name in ('SCHEDULES.json','stage_observer.py'):
            assert (ROOT/name).read_bytes()==(prior/name).read_bytes(),name
    for path,digest in declared['source_files'].items():
        assert sha(path)==digest,path
        files[path]=digest
    for task in protocol()['tasks']:
        for i,spec in enumerate(cases(task)):
            assert spec['case_id']==i and spec['width']==1 and 1<=spec['start']<=7
            assert sha(spec['pair_path'])==spec['pair_sha256']
            files[spec['pair_path']]=spec['pair_sha256']
            source_for_spec(spec)
    for spec in declared['existing_interventions']:source_for_spec(spec,'source_intervention')
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),*ROOT.glob('*.md'),
              ROOT/'robotwin_root/script/eval_policy.py',ROOT/'robotwin_root/script/test_render.py']:
        files[str(p.resolve())]=sha(p)
    prediction_root=ROOT.parent/'rescue_trigger_discovery_20261119_v1'
    for name in ('score_window_predictions.py','freeze_window_predictions.py','evaluate.py','features.py'):
        p=prediction_root/name; files[str(p.resolve())]=sha(p)
    write(ROOT/'MANIFEST.json',dict(files=files,new_rollouts=27,reused_windows=8,independent_scenes=5,
        full_grid_windows=35,retrospective_scene_selection=True,all_windows_run_even_after_success=True,
        predictions_frozen_before_new_outcomes=True,stage_schema_unchanged=True))
    print('SEALED',sha(ROOT/'MANIFEST.json'),len(files),flush=True)
if __name__=='__main__':main()
