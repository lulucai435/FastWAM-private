import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(kind):
    m = read(ROOT / 'jobs' / kind / 'manifest.json')
    for name, expected in m['files'].items():
        if sha(name) != expected:
            raise RuntimeError('Pinned input changed: ' + name)
    return m


if __name__ == '__main__':
    import sys
    m = verify(sys.argv[1])
    print('JOB_MANIFEST_VERIFIED', sys.argv[1], len(m['files']), flush=True)
