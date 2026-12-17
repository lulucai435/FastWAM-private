"""Small artifact helpers, no model imports."""
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def validate_plan(path):
    plan = read(path)
    for row in plan['files']:
        assert sha(row['path']) == row['sha256'], row['path']
    source = Path(plan['source'])
    manifest = read(source / 'SOURCE_MANIFEST.json')
    for row in manifest['files']:
        assert sha(source / row['path']) == row['sha256'], row['path']
    assert plan['expected_action_nfe'] == 0
    assert plan['states'] == 772 and plan['layers'] == list(range(30))
    return plan
