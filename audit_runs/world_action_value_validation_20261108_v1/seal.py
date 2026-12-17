"""Seal new validation code and the complete frozen dependency closure."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROBE = ROOT.parent / 'world_action_value_probe_20261108_v2'
SOURCE = ROOT.parent / 'dynamic_budget_value_20261103_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify():
    manifest = read(ROOT / 'MANIFEST.json')
    for path, digest in manifest['files'].items():
        assert sha(path) == digest, ('Manifest mismatch', path)
    print('MANIFEST_VERIFIED', len(manifest['files']), flush=True)
    return sha(ROOT / 'MANIFEST.json')


def main(check=False):
    if check:
        return verify()
    target = ROOT / 'MANIFEST.json'
    assert not target.exists(), 'Never reseal an existing run'
    required = ('prepare.py', 'seal.py', 'worker.sh', 'collect.py', 'analysis.py',
                'validation_runtime.py', 'COHORT.json', 'SCHEDULES.json', 'PROTOCOL.json',
                'DATA_AUDIT.json', 'LOCAL_VALIDATION.json')
    files = {str(ROOT / name): sha(ROOT / name) for name in required}
    for pattern in ('*.py', 'tests/*.py', 'LOCAL_TESTS*.json', 'LOCAL_VALIDATION.json'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                files[str(path)] = sha(path)
    parent = read(PROBE / 'MANIFEST.json')
    assert len(parent['files']) == 150
    for path, digest in parent['files'].items():
        assert sha(path) == digest, ('V2 dependency changed', path)
        files[path] = digest
    files[str(PROBE / 'MANIFEST.json')] = sha(PROBE / 'MANIFEST.json')
    files[str(SOURCE / 'runtime_features.py')] = sha(SOURCE / 'runtime_features.py')
    for name in ('COHORT.json', 'DATA_AUDIT.json', 'PROTOCOL.json'):
        for path, digest in read(ROOT / name)['source_pins'].items():
            assert sha(path) == digest, ('Source pin changed', path)
            files[path] = digest
    schedule = read(ROOT / 'SCHEDULES.json')
    files[schedule['source']] = schedule['source_sha256']
    selected = read(ROOT / 'COHORT.json')['rows']
    assert len(selected) == 144
    for row in selected:
        assert row['split'] in ('train', 'validation')
        assert sha(row['file']) == row['observation_sha256']
        files[row['file']] = row['observation_sha256']
    forbidden = {str(Path(row['file']).resolve()) for row in read(SOURCE / 'COHORT.json')['rows']
                 if row['split'] in ('test', 'test_unseen')}
    # Some selected development inputs have historical paths containing /test/;
    # prohibit current excluded test assets by exact cohort identity instead.
    for path in files:
        resolved = Path(path).resolve()
        assert str(resolved) not in forbidden, ('Excluded test input was pinned', path)
        assert not resolved.is_relative_to(SOURCE / 'test_dataset'), path
    for path, digest in files.items():
        assert sha(path) == digest, path
    manifest = dict(schema_version=1, files=files,
        parent_probe_manifest_sha256=sha(PROBE / 'MANIFEST.json'),
        parent_dependency_count=150, selected_input_rows=144,
        scope='New local development validation plus complete frozen V2 dependency closure; no current test inputs or labels',
        model_identity=parent['model_identity'],
        checkpoint_verification='Frozen model_io verifies full checkpoint SHA before loading',
        editing_policy='After sealing, code/protocol/inputs are immutable; modifications require a new version')
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
