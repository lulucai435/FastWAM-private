"""Frozen, read-only diagnostic preflight; never invokes a model or simulator."""
import hashlib
import json

from diagnostic_helpers import HERE, PREVIOUS, RAW, SOURCE, read, sha


def verify():
    manifest = read(HERE / 'MANIFEST.json')
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest['content_sha256']
    for item in manifest['files']:
        assert sha(HERE / item['path']) == item['sha256'], item['path']
    params = read(HERE / 'PARAMETERS.json')
    assert sha(PREVIOUS / 'MANIFEST.json') == 'f893192e62ba70557a5e8b81f08d1be475220e71ce4ea9ff390ebe0503281b3c'
    for item in read(PREVIOUS / 'MANIFEST.json')['files']:
        assert sha(PREVIOUS / item['path']) == item['sha256']
    assert sha(PREVIOUS / 'INPUTS.json') == 'f03ba5091ab305f18ab080a4aaf7aec7d64d828839039708c0d8dcd41720ad96'
    source_manifest = read(SOURCE / 'SOURCE_MANIFEST.json')
    assert hashlib.sha256(json.dumps(source_manifest['files'], sort_keys=True).encode()).hexdigest() == params['production_source_sha256']
    for item in source_manifest['files']:
        assert sha(SOURCE / item['path']) == item['sha256']
    assert sha(RAW / 'config.yaml') == params['reference_config_sha256']
    assert sha(RAW / 'runtime.json') == params['reference_runtime_sha256']
    cat = read(PREVIOUS / 'INPUTS.json')
    assert params['states'] == cat['states'][:2]
    assert params['states'][1]['key'] == ['libero_10', 0, 0, 1]
    for s in params['states']:
        assert sha(s['file']) == s['sha256']
        assert sha(RAW / f"state{s['id']:04d}.json") == params['reference_record_sha256'][str(s['id'])]
    print('DIAGNOSTIC_PREFLIGHT_PASS', flush=True)
    return params


if __name__ == '__main__':
    verify()
