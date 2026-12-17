"""Freeze this implementation and its complete inherited source dependency set."""
import hashlib
import json
from common import ROOT,PARENT,read,write,sha

def main():
    target=ROOT/'MANIFEST.json'
    assert not target.exists(),'Do not modify a sealed experiment; create a new version'
    schedules=read(ROOT/'SCHEDULES.json')
    for arm in schedules['arms']:
        assert len(arm['mask'])==10 and all(len(row)==30 for row in arm['mask'])
        assert sum(not skip for row in arm['mask'] for skip in row)==arm['calls']
        assert not any(arm['mask'][0]) and not any(arm['mask'][1][:3])
        digest=hashlib.sha256(json.dumps(arm['mask'],separators=(',',':')).encode()).hexdigest()
        # Existing masks carry the historical serialization digest; preserve it.
        if 'mask_sha256' not in arm:arm['mask_sha256']=digest
    write(ROOT/'SCHEDULES.json',schedules)
    files=read(PARENT/'MANIFEST.json')['files']
    for p,digest in files.items():assert sha(p)==digest,p
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    paths=[*ROOT.glob('*.py'),ROOT/'worker.sh',ROOT/'README_ZH.md',ROOT/'LOCAL_VALIDATION.json',ROOT/'PROTOCOL.json',ROOT/'SCHEDULES.json',ROOT/'USED_SEEDS.json',ROOT/'robotwin_root/script/eval_policy.py']
    for path in paths:files[str(path)]=sha(path)
    write(target,dict(files=files,frozen_before_new_scene_admission=True,teacher_actions=165,
        split_scene_counts=dict(train=12,calibration=4,confirmation=8,pilot=20,extra_confirmation=8),
        expected_SR_rollouts=120,maximum_extra_confirmation_rounds=1))
    print('SEALED',sha(target),len(files))

if __name__=='__main__':main()
