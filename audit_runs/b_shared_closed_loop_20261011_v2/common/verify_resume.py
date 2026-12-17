"""SCO-only real smoke replay: prove completed outputs are not overwritten.

Run after environment smoke passes, using the same native-manager command again.
This does not fabricate episodes or remove results to simulate interruption.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def snapshot(root, benchmark):
    result = {}
    scope = root / 'runs' / 'smoke' / benchmark
    for path in scope.rglob('*'):
        if not path.is_file():
            continue
        # Native managers may rewrite aggregate summaries/logs. Immutable episode
        # records, videos, per-plan traces and completed task results must survive.
        protected = ('episodes' in path.relative_to(scope).parts
                     or path.suffix == '.mp4'
                     or (path.name.startswith('gpu') and '_task' in path.name and path.name.endswith('_results.json'))
                     or path.name.startswith('_result_')
                     or path.name in ('METHOD_COMPLETE.json', 'STAGE_COMPLETE.json'))
        if protected:
            stat = path.stat()
            result[str(path.relative_to(root))] = {'sha256': digest(path), 'bytes': stat.st_size,
                                                  'mtime_ns': stat.st_mtime_ns}
    pair_root = root / 'pairs' / 'smoke' / benchmark
    for path in pair_root.rglob('*.json'):
        stat = path.stat()
        result[str(path.relative_to(root))] = {'sha256': digest(path), 'bytes': stat.st_size,
                                              'mtime_ns': stat.st_mtime_ns}
    return result


def verify(root, benchmark, command, evidence_path):
    manifest = json.loads((root / 'EXECUTION_MANIFEST.json').read_text())
    scope = root / 'runs' / 'smoke' / benchmark
    gate = json.loads((scope / 'STAGE_COMPLETE.json').read_text())
    assert gate['code_sha'] == manifest['code_sha']
    assert set(gate['methods']) == {'Full', 'B_shared_50', 'B_shared_25'}
    records = [p for p in scope.rglob('*.json') if p.stem.isdigit() and 'episodes' in p.parts]
    expected = 9 if benchmark == 'libero' else 12
    assert len(records) == expected
    for path in records:
        row = json.loads(path.read_text())
        assert row['code_sha'] == manifest['code_sha']
        assert row['num_replans'] == len(row['runtime']) > 0
        assert path.with_suffix('.plans.jsonl').is_file()
    assert command and not evidence_path.exists(), 'Use a new evidence path per attempt'
    before = snapshot(root, benchmark)
    assert before
    start = time.time()
    completed = subprocess.run(command, check=False)
    after = snapshot(root, benchmark)
    evidence = {'benchmark': benchmark, 'code_sha': manifest['code_sha'], 'command': command,
                'start_unix': start, 'end_unix': time.time(), 'returncode': completed.returncode,
                'real_completed_episodes': expected, 'before': before, 'after': after,
                'passed': completed.returncode == 0 and before == after,
                'scope': 'completed smoke task/episode replay; partial interruption not simulated'}
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    with evidence_path.open('x') as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
    assert evidence['passed'], f'Resume modified protected files or failed: {evidence_path}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--benchmark', choices=['libero', 'robotwin'], required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    verify(args.root.resolve(), args.benchmark, command, args.evidence)
