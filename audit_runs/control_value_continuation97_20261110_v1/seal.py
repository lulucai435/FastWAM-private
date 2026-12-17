"""Seal the new causal intervention and its inherited dependencies before GPU execution."""
from common import ROOT,PARENT,read,write,sha,protocol
from pathlib import Path
def main():
    target=ROOT/'MANIFEST.json';assert not target.exists()
    files=read(PARENT/'MANIFEST.json')['files']
    for p,d in files.items():assert sha(p)==d,p
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    prior=Path(protocol()['paired_continuation165_root'])
    assert sha(prior/'MANIFEST.json')==protocol()['paired_continuation165_manifest_sha256']
    for p,d in read(prior/'MANIFEST.json')['files'].items():assert sha(p)==d;files[p]=d
    files[str(prior/'MANIFEST.json')]=sha(prior/'MANIFEST.json')
    receipt=read(prior/'results/COMPLETE.json')
    for p,d in {**receipt['files'],**receipt['evidence']}.items():assert sha(p)==d;files[p]=d
    files[str(prior/'results/COMPLETE.json')]=sha(prior/'results/COMPLETE.json')
    builder=ROOT.parent/'control_value_labels_20261110_v1/build.py'
    files[str(builder)]=sha(builder)
    for p in prior.glob('runs/*/control165/forks/*.json'):
        f=read(p);assert sha(f['actions_path'])==f['actions_sha256'];files[f['actions_path']]=f['actions_sha256']
    for p,d in read(ROOT/'COHORT.json')['source_pins'].items():assert sha(p)==d;files[p]=d
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),ROOT/'PROTOCOL.json',ROOT/'COHORT.json',ROOT/'SCHEDULES.json',ROOT/'README_ZH.md',ROOT/'LOCAL_VALIDATION.json',ROOT/'robotwin_root/script/eval_policy.py']:
        files[str(p)]=sha(p)
    write(target,dict(files=files,selection_before_any_branch_rollout=True,expected_rollouts=24,source_episodes=6))
    print('SEALED',sha(target),len(files),flush=True)
if __name__=='__main__':main()
