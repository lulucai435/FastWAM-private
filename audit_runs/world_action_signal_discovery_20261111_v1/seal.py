from signal_common import ROOT, PARENT, read, write, sha


def main():
    target=ROOT/'MANIFEST.json';assert not target.exists()
    files=read(PARENT/'MANIFEST.json')['files']
    files[str(PARENT/'MANIFEST.json')]=sha(PARENT/'MANIFEST.json')
    files.update(read(ROOT/'COHORT.json')['source_pins'])
    for path,digest in files.items():assert sha(path)==digest,path
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),ROOT/'PROTOCOL.json',ROOT/'COHORT.json',ROOT/'SCHEDULES.json',ROOT/'README_ZH.md',ROOT/'LOCAL_VALIDATION.json']:
        files[str(p)]=sha(p)
    write(target,dict(files=files,expected_states=400,source_episodes=16,no_sr=True))
    print('SEALED',sha(target),len(files),flush=True)


if __name__=='__main__':main()
