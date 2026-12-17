"""Seal the closed-loop study against the completed offline schedule bank."""
import hashlib
import json
from common import ROOT, cases, read, protocol, sha, write


def schedule_spec(source):
    mask = source['mask']
    assert len(mask)==10
    assert all(len(step)==30 and all(type(x) is bool for x in step) and not all(step) for step in mask)
    assert not any(mask[0]) and not any(mask[-1]) and not any(mask[1][:3])
    assert sum(step.count(False) for step in mask)==97
    digest = hashlib.sha256(json.dumps(mask,separators=(',', ':')).encode()).hexdigest()
    return dict(calls=97, mask=mask, mask_sha256=digest)


def main():
    root = ROOT.parent
    complete = read(root/'COMPLETE.json')
    assert complete=={'calibrated':384,'validated':288}
    path = root/'SCHEDULES.json'
    bank = read(path)
    tasks, specs = protocol()['tasks'], {}
    for task in tasks:
        assert len(cases(task)) == 12
        specs[task] = {name:schedule_spec(original) for name, original in
                       [('fixed97',bank['shared_frozen']),('shared_new',bank['shared_new']),
                        ('task97',bank['by_task'][task])]}
    outputs = {'tasks':specs,'offline_schedule_source_sha256':sha(path)}
    destination = ROOT/'SCHEDULES.json'
    if destination.exists():
        assert read(destination)==outputs
    else:
        write(destination,outputs)
    files = [*ROOT.glob('*.py'), *ROOT.glob('*.sh'), *ROOT.glob('robotwin_root/script/*.py'),
             ROOT/'CASES.json', ROOT/'PROTOCOL.json',destination,path,root/'MANIFEST.json']
    data = dict(files={str(p):sha(p) for p in files})
    manifest = ROOT/'MANIFEST.json'
    if manifest.exists():
        assert read(manifest)==data
    else:
        write(manifest,data)


if __name__=='__main__':
    main()
