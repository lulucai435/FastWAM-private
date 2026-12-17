"""Compare six methods, accepting and verifying the dustbin expert amendment."""
import importlib.util
import sys
from pathlib import Path

AUDIT=Path(__file__).resolve().parent.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
fixed=module('fixed_common',AUDIT/'global_static25_75_rollout_20261027_v1/run_common.py')
recovery=module('recovery_common',AUDIT/'global_dynamic_rollout_20261026_v1/recovery_v3/run_common.py')
base_loader=fixed.load_episode
def load_episode(task,method,index):
    row=base_loader(task,method,index) if method in fixed.METHODS else recovery.load_episode(task,method,index)
    if row:
        pair=fixed.read(row['pair_path'])
        if 'admission_amendment_sha256' in pair:
            assert pair['admission_amendment_sha256']==fixed.sha(recovery.RECOVERY/'MANIFEST.json')
            assert pair['pairing_base_manifest_sha256']==fixed.sha(recovery.ROOT/'recovery_v2/MANIFEST.json')
    return row
fixed.load_episode=load_episode;sys.modules['run_common']=fixed
analyzer=module('six_analyzer',fixed.ROOT/'analyze.py')
if __name__=='__main__':
    analyzer.analyze(fixed.read(fixed.ROOT/'PROTOCOL.json')['tasks'],Path(__file__).resolve().parent/'results_six')
