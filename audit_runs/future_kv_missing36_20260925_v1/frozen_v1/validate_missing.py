"""CPU-only source, input and missing-state census checks; no overlap replay."""
import hashlib
import json
from pathlib import Path

from common import HERE, PREVIOUS, RAW, catalog, read, sha


def verify():
    manifest = read(HERE / 'MANIFEST.json')
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest['content_sha256']
    for item in manifest['files']:
        assert sha(HERE / item['path']) == item['sha256'], item['path']
    previous = PREVIOUS / 'frozen_v2'
    assert sha(previous / 'MANIFEST.json') == 'f893192e62ba70557a5e8b81f08d1be475220e71ce4ea9ff390ebe0503281b3c'
    for item in read(previous / 'MANIFEST.json')['files']:
        assert sha(previous / item['path']) == item['sha256']
    cat = catalog()
    source = Path(cat['production_source'])
    sm = read(source / 'SOURCE_MANIFEST.json')
    assert hashlib.sha256(json.dumps(sm['files'], sort_keys=True).encode()).hexdigest() == cat['production_source_sha256']
    for item in sm['files']:
        assert sha(source / item['path']) == item['sha256']
    selection = read(HERE / 'MISSING_INPUTS.json')
    assert selection['controls'] == [] and selection['exact_replay_gate'] is False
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
    assert len({tuple(s['key'][:3]) for s in missing}) == 36
    assert len({tuple(s['key'][:2]) for s in missing}) == 12
    assert len({s['key'][0] for s in missing}) == 4
    assert all(s['key'][-1] == 0 and not s['has_previous'] for s in missing)
    for state in missing:
        assert sha(state['file']) == state['sha256']
    assert sha(RAW / 'config.yaml') == selection['reference_config_sha256']
    print('MISSING36_CPU_PREFLIGHT_PASS: 36 missing, zero overlap controls', flush=True)
    return cat, selection


if __name__ == '__main__':
    verify()
