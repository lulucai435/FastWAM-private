"""Freeze the complete dynamic experiment before collecting new gain labels."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text())
    for filename,digest in manifest['files'].items():assert sha(filename)==digest,filename
    print('MANIFEST_VERIFIED',len(manifest['files']),flush=True)
    return sha(ROOT/'MANIFEST.json')


def main(check):
    if check:return verify()
    assert not (ROOT/'MANIFEST.json').exists()
    pins={}
    for parent in ('world_action_value_validation_20261108_v1','corrected_budget_sr_20261109_v1'):
        path=ROOT.parent/parent/'MANIFEST.json'
        manifest=json.loads(path.read_text());pins[str(path)]=sha(path)
        for filename,digest in manifest['files'].items():
            assert sha(filename)==digest,filename
            assert filename not in pins or pins[filename]==digest
            pins[filename]=digest
    frontier=ROOT.parent/'corrected_budget_frontier_20261108_v1/SCHEDULES.json'
    pins[str(frontier)]=sha(frontier)
    for path in ROOT.glob('*.py'):ast.parse(path.read_text())
    subprocess.run(['bash','-n',str(ROOT/'worker.sh')],check=True)
    validation=json.loads((ROOT/'LOCAL_VALIDATION.json').read_text());assert validation['passed']
    for pattern in ('*.py','*.sh','*.json','robotwin_root/script/*'):
        for p in ROOT.glob(pattern):
            if p.is_file():pins[str(p.resolve())]=sha(p)
    (ROOT/'MANIFEST.json').write_text(json.dumps(dict(files=pins,
        frozen_before_new_labels=True,collection_states=144,expected_new_rollouts=120,
        methods=['world_action','random','baseline','motion','fixed97','fixed165'],
        deployment_model_freeze='deployment/COMPLETE.json binds resulting FIT to this manifest before any rollout',
        no_outcome_based_controller_selection=True),indent=2)+'\n')
    print('SEALED',len(pins),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');main(parser.parse_args().check)
