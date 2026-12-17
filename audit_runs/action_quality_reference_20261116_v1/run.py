"""Execute one frozen relative-quality experiment; CPU only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
V4 = ROOT.parent / 'action_quality_gate_20261116_v4'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def seal():
    path = ROOT / 'MANIFEST.json'
    if path.exists():
        manifest = read(path)
    else:
        files = dict(read(V4 / 'MANIFEST.json')['files'])
        for file, expected in read(ROOT / 'REFERENCE_CASES.json')['source_files'].items():
            if file in files and files[file] != expected:
                raise RuntimeError(('Conflicting source', file))
            files[file] = expected
        for file in [V4 / 'MANIFEST.json', ROOT / 'PROTOCOL.json', ROOT / 'run.py',
                     ROOT / 'analyze_reference.py', ROOT / 'test_reference.py',
                     ROOT / 'REFERENCE_CASES.json', ROOT / 'REFERENCE_AUDIT_ZH.md', ROOT / 'MODEL_DESIGN_ZH.md',
                     V4 / 'results_augmented/RESULTS.json', V4 / 'results_augmented/PREDICTIONS.json']:
            files[str(file)] = sha(file)
        manifest = dict(stage='previous_plan_relative_quality_cpu', files=files,
                        parent_manifest_sha256=sha(V4 / 'MANIFEST.json'))
    for file, expected in manifest['files'].items():
        if sha(file) != expected:
            raise RuntimeError(('Frozen input changed', file))
    if not path.exists():
        write(path, manifest)
    print('REFERENCE_MANIFEST_VERIFIED', len(manifest['files']), sha(path), flush=True)


def main():
    if (ROOT / 'jobs/COMPLETE.json').exists():
        raise RuntimeError('Already completed')
    seal()
    write(ROOT / 'jobs/PROGRESS.json', dict(stage='relative_quality_fit', manifest_sha256=sha(ROOT / 'MANIFEST.json')))
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([str(ROOT.parents[1] / '.venv/bin/python'), str(ROOT / 'analyze_reference.py')],
                   env=env, cwd=ROOT, check=True, timeout=1200)
    results = read(ROOT / 'results/RESULTS.json')
    write(ROOT / 'jobs/COMPLETE.json', dict(status='relative_quality_probe_complete',
        history_states=32, new_rollouts=0, new_gpu_feature_passes=0,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'), results_sha256=sha(ROOT / 'results/RESULTS.json'),
        primary_conclusion=results['primary_conclusion'],
        rollout_candidate_selection=results['rollout_candidate_selection']))
    write(ROOT / 'jobs/PROGRESS.json', dict(stage='complete'))
    print('REFERENCE_COMPLETE', results['rollout_candidate_selection'], flush=True)


if __name__ == '__main__':
    main()
