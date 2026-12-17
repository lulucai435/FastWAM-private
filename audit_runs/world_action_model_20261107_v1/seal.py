"""Pin local implementation, immutable base runtime and fixed input lineage."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main(check=False):
    target=ROOT/'MANIFEST.json'
    if check:
        files=json.loads(target.read_text())['files']
        for path,digest in files.items():
            assert sha(path)==digest,path
        print('MANIFEST_VERIFIED',len(files),flush=True)
        return
    assert not target.exists(),'Do not reseal a submitted experiment'
    names=['prepare.py','world_runtime.py','test_world_runtime.py','run_experiment.py','report.py',
           'worker.sh','seal.py','submit.py','monitor.py','COHORT.json','SCHEDULES.json','PROTOCOL.json','plan.json',
           'LOCAL_TESTS.log']
    files={str(ROOT/name):sha(ROOT/name) for name in names}
    for path in (ROOT/'inputs').glob('*.npz'):
        files[str(path)]=sha(path)
    for name in ('source_manifest.json','experiment_manifest.json','BASE_EXECUTION_MANIFEST.json',
                 'model_io.py','protocol.py','legacy_runtime.py','runtime.py'):
        files[str(BASE/name)]=sha(BASE/name)
    # Flatten immutable model-source pins so a worker checks code before import.
    for manifest in ('source_manifest.json','experiment_manifest.json'):
        for name,digest in json.loads((BASE/manifest).read_text())['files'].items():
            path=BASE/name
            assert sha(path)==digest,(manifest,name)
            files[str(path)]=digest
    kernel=ROOT.parent/'world_action_refresh_20261105_v1/partition_attention.py'
    files[str(kernel)]=sha(kernel)
    for name in ('COHORT.json','SCHEDULES.json'):
        obj=json.loads((ROOT/name).read_text())
        if name=='COHORT.json':
            files.update(obj['source_sha256'])
        else:
            files[obj['source']]=obj['source_sha256']
    target.write_text(json.dumps(dict(schema_version=1,files=files,
        scope='Frozen eight-state inference screen; base model weight digests verified by pinned model_io at load.'),
        ensure_ascii=False,indent=2)+'\n')
    main(True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true')
    main(p.parse_args().check)
