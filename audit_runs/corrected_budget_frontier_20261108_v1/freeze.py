"""Pin this small sweep and its existing runtime/input dependencies before use."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    target = ROOT / 'SOURCE_MANIFEST.json'
    if args.check:
        files = json.loads(target.read_text())['files']
    else:
        assert not target.exists(), 'Already frozen; use a new experiment version for changes'
        prior = ROOT.parent / 'world_action_value_probe_20261108_v2/MANIFEST.json'
        files = json.loads(prior.read_text())['files'].copy()
        files[str(prior)] = sha(prior)
        for name in ('freeze.py', 'worker.sh', 'run_experiment.py', 'prepare_schedules.py',
                     'SCHEDULES.json', 'COHORT.json', 'PROTOCOL.json'):
            path = ROOT / name
            files[str(path)] = sha(path)
        for state in json.loads((ROOT / 'COHORT.json').read_text())['states']:
            files[state['file']] = state['observation_sha256']
        files.update(json.loads((ROOT / 'SCHEDULES.json').read_text())['provenance']['files'])
    for path, digest in files.items():
        assert sha(path) == digest, path
    if not args.check:
        target.write_text(json.dumps(dict(files=files, scope='Fixed candidate bank, exposed development inputs and frozen runtime; model_io separately verifies checkpoint and stats'), indent=2) + '\n')
    print('SOURCE_MANIFEST_VERIFIED', len(files), sha(target), flush=True)


if __name__ == '__main__':
    main()
