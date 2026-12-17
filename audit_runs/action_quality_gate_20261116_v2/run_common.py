"""Helpers for the independently sealed v2 collection and analysis stages."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def verify(path=None):
    path = Path(path or ROOT / 'MANIFEST.json')
    manifest = read(path)
    for file, digest in manifest['files'].items():
        if sha(file) != digest:
            raise RuntimeError(('Sealed input changed', file))
    print('MANIFEST_VERIFIED', path.name, len(manifest['files']), flush=True)
    return manifest
