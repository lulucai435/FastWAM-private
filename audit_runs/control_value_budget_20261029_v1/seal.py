"""Pin all new code and reused immutable model/data/representation dependencies."""
from trial import *


def main():
    assert not (ROOT/'MANIFEST.json').exists()
    assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
    pins=dict(read(PILOT/'MANIFEST.json')['files'])
    def pin(p, expected=None):
        p=Path(p);actual=sha(p)
        assert expected is None or actual==expected,p
        assert str(p) not in pins or pins[str(p)]==actual,p
        pins[str(p)]=actual
    pin(PILOT/'MANIFEST.json')
    for p in [PILOT/'fit/SELECTION.json',PILOT/'fit/COMPLETE.json']:
        pin(p)
    for p in (PILOT/'fit/models').glob('*/*'):
        if p.is_file() and p.suffix in ('.pt','.json'):
            pin(p)
    for group in ('development','test'):
        pin(PILOT/'jobs'/group/'inputs/INPUTS.json')
        pin(PILOT/'jobs'/group/'inputs/COMPLETE.json')
        for row in records(group):
            pin(row['file'],row['observation_sha256'])
            folder=PILOT/'collected'/group/f'{row["id"]:05d}'
            receipt=read(folder/'COMPLETE.json')
            assert receipt['manifest_sha256']==sha(PILOT/'MANIFEST.json')
            pin(folder/'COMPLETE.json')
            for f,h in receipt['files'].items():pin(folder/f,h)
    for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),*ROOT.glob('jobs/*/plan.json')]:
        pin(p)
    dump(ROOT/'MANIFEST.json',dict(files=pins,protocol='Two exploratory lanes; pinned original source and assets'))
    print('SEALED',len(pins),'files')


if __name__=='__main__':
    main()
