"""Verify the pinned baseline without importing CUDA or changing old audits."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify(include_assets=False):
    manifest = json.loads((ROOT / 'baseline.json').read_text())
    entries = dict(manifest['pinned_files'])
    if include_assets:
        entries.update(manifest['model_assets'])
    for name, expected in entries.items():
        actual = sha(name)
        if actual != expected:
            raise RuntimeError('Baseline file changed: ' + name)
    return {'status': 'PASS', 'checked_files': len(entries),
            'model_assets_hashed': include_assets,
            'baseline_sha256': sha(ROOT / 'baseline.json'),
            'gpu_replay_performed': False, 'sr_measured': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.assets), indent=2))
