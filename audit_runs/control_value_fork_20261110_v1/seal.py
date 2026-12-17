"""Seal the new causal intervention and its inherited dependencies before GPU execution."""
from common import ROOT,PARENT,read,write,sha
def main():
    target=ROOT/'MANIFEST.json';assert not target.exists()
    files=read(PARENT/'MANIFEST.json')['files']
    for p,d in files.items():assert sha(p)==d,p
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    for p,d in read(ROOT/'COHORT.json')['source_pins'].items():assert sha(p)==d;files[p]=d
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),ROOT/'PROTOCOL.json',ROOT/'COHORT.json',ROOT/'SCHEDULES.json',ROOT/'README_ZH.md',ROOT/'LOCAL_VALIDATION.json',ROOT/'robotwin_root/script/eval_policy.py']:
        files[str(p)]=sha(p)
    write(target,dict(files=files,selection_before_any_branch_rollout=True,expected_rollouts=24,source_episodes=6))
    print('SEALED',sha(target),len(files),flush=True)
if __name__=='__main__':main()
