from common import ROOT, PARENT, read, write, sha


def main():
    assert not (ROOT/'MANIFEST.json').exists()
    files=dict(read(PARENT/'MANIFEST.json')['files'])
    for p,h in files.items():assert sha(p)==h,p
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    for p,h in read(ROOT/'CASES.json')['source_files'].items():assert sha(p)==h;files[p]=h
    paths=[*ROOT.glob('*.py'),*ROOT.glob('*.json'),ROOT/'worker.sh',
           ROOT/'robotwin_root/script/eval_policy.py',ROOT/'robotwin_root/script/test_render.py']
    for p in paths:files[str(p)]=sha(p)
    write(ROOT/'MANIFEST.json',dict(files=files,retrospective_selected_scene_diagnostic=True,
        parameters_frozen_before_new_rollouts=True,maximum_rollouts=read(ROOT/'PROTOCOL.json')['maximum_rollouts']))
    print('SEALED',sha(ROOT/'MANIFEST.json'),len(files),flush=True)


if __name__=='__main__':main()
