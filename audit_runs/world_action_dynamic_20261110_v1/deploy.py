"""Freeze all prespecified fitted controllers before any pilot rollout."""
import argparse
import shutil
from pathlib import Path
from run_common import ROOT, read, write, sha


def main(analysis):
    source=Path(analysis)
    complete=read(source/'COMPLETE.json')
    for filename,digest in complete['files'].items():assert sha(source/filename)==digest
    value=read(source/'FIT.json')
    assert value['candidate_calls']==[97,165] and not value['test_accessed']
    assert set(('plus_interaction','baseline','motion_only'))<=value['methods'].keys()
    out=ROOT/'deployment';out.mkdir(exist_ok=True)
    if (out/'COMPLETE.json').exists():
        assert sha(out/'FIT.json')==sha(source/'FIT.json');return
    assert not list((ROOT/'runs').glob('*/*/episodes/*.json'))
    shutil.copy2(source/'FIT.json',out/'FIT.json')
    write(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),fit_sha256=sha(out/'FIT.json'),
        source_fit=str(source/'FIT.json'),source_complete_sha256=sha(source/'COMPLETE.json'),
        selected_by_validation_outcome=False,methods=['plus_interaction','baseline','motion_only'],
        pilot_runs_even_if_offline_increment_negative=True))
    print('CONTROLLERS_FROZEN',sha(out/'FIT.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('analysis');main(parser.parse_args().analysis)
