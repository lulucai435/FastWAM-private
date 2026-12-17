"""Hash and census preflight for the finite offline recovery job."""
import hashlib
import json

from common import HERE, PREVIOUS, RAW, catalog, read, sha


def verify():
    manifest = read(HERE / 'MANIFEST.json')
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest['content_sha256']
    for item in manifest['files']:
        assert sha(HERE / item['path']) == item['sha256'], item['path']
    previous = PREVIOUS / 'frozen_v2'
    assert sha(previous / 'MANIFEST.json') == 'f893192e62ba70557a5e8b81f08d1be475220e71ce4ea9ff390ebe0503281b3c'
    for item in read(previous / 'MANIFEST.json')['files']:
        assert sha(previous / item['path']) == item['sha256'], item['path']
    cat = catalog()
    from pathlib import Path
    source = Path(cat['production_source'])
    sm = read(source / 'SOURCE_MANIFEST.json')
    assert hashlib.sha256(json.dumps(sm['files'], sort_keys=True).encode()).hexdigest() == cat['production_source_sha256']
    for item in sm['files']:
        assert sha(source / item['path']) == item['sha256']
    selection = read(HERE / 'RECOVERY_INPUTS.json')
    inventory = read(RAW / 'EXTRACTION_COMPLETE.json')
    pinned = {item['file']: item['sha256'] for item in inventory['states']}
    missing = []
    for state in cat['states']:
        path = RAW / f"state{state['id']:04d}.json"
        assert sha(path) == pinned[path.name]
        old = read(path)
        assert old['key'] == state['key']
        if state['has_next'] and old['current'] is None:
            missing.append(state)
    assert selection['missing'] == missing and len(missing) == 36
    assert all(s['key'][-1] == 0 for s in missing)
    controls = selection['controls']
    assert len(controls) == 12 and len({tuple(s['key'][:2]) for s in controls}) == 12
    for state in controls:
        assert state == cat['states'][state['id']]
        assert state['has_previous'] and state['has_next']
        old = read(RAW / f"state{state['id']:04d}.json")
        assert old['current'] is not None
    for state in missing + controls:
        assert sha(state['file']) == state['sha256']
    print('RECOVERY_CPU_PREFLIGHT_PASS: 36 missing + 12 overlap controls', flush=True)
    return cat, selection


if __name__ == '__main__':
    verify()
