import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'world_action_temporal_20261110_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'


def read(p): return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(data)
    return h.hexdigest()


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(p)


def masks(): return {a['calls']: a for a in read(ROOT / 'SCHEDULES.json')['arms']}
def protocol(): return read(ROOT / 'PROTOCOL.json')


def verify():
    for path, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
    print('MANIFEST_VERIFIED', flush=True)
