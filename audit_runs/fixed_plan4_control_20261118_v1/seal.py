"""Freeze a six-scene fixed-position follow-up control before execution."""
from common import ROOT,PARENT,read,write,sha


def main():
    assert not (ROOT/'MANIFEST.json').exists()
    files=dict(read(PARENT/'MANIFEST.json')['files'])
    for p,h in files.items():assert sha(p)==h,p
    for p in [PARENT/'MANIFEST.json',PARENT/'jobs/COMPLETE.json',PARENT/'results/RESULTS.json']:
        files[str(p)]=sha(p)
    for p,h in read(ROOT/'CASES.json')['source_files'].items():
        assert sha(p)==h;files[p]=h
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),ROOT/'README_ZH.md',
              ROOT/'robotwin_root/script/eval_policy.py',ROOT/'robotwin_root/script/test_render.py']:
        files[str(p.resolve())]=sha(p)
    write(ROOT/'MANIFEST.json',dict(files=files,maximum_rollouts=6,
        control='fixed plan_index0=3 once',parameters_frozen_before_rollouts=True,
        cohort='All6 existing stage-pilot scenes; no new admission; follow-up control, not held-out cohort'))
    print('SEALED',sha(ROOT/'MANIFEST.json'),len(files),flush=True)


if __name__=='__main__':main()
