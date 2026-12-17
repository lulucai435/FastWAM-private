"""Pin experiment code/specs and inherited runtime sources before admission."""
from common import ROOT, PARENT, read, write, sha


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Never silently reseal a started experiment'
    inherited=read(PARENT/'MANIFEST.json')
    files=dict(inherited['files'])
    for p,h in files.items():assert sha(p)==h,p
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    paths=[*ROOT.glob('*.py'),*ROOT.glob('*.json'),*ROOT.glob('*.sh'),
           ROOT/'RULES_ZH.md',ROOT/'robotwin_root/script/eval_policy.py',ROOT/'robotwin_root/script/test_render.py']
    for p in paths:
        assert p.is_file(),p
        files[str(p.resolve())]=sha(p)
    write(ROOT/'MANIFEST.json',dict(files=files,maximum_rollouts=18,
        prospective=True,parameters_frozen_before_admission=True,
        canonical_pair_policy='Created by baseline expert admission, immutable thereafter; hash journal recorded; not preselected by policy outcome'))
    print('SEALED',sha(ROOT/'MANIFEST.json'),len(files),flush=True)


if __name__=='__main__':main()
