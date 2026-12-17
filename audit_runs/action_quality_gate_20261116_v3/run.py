"""Run both predeclared shared-quality training modes from sealed evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / 'action_quality_gate_20261116_v2'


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
        files = dict(read(V2 / 'ANALYSIS_MANIFEST.json')['files'])
        for file in [V2 / 'ANALYSIS_MANIFEST.json', ROOT / 'PROTOCOL.json', ROOT / 'run.py',
                     ROOT / 'analyze_v3.py', ROOT / 'test_analysis_v3.py', ROOT / 'MODEL_DESIGN_ZH.md',
                     V2 / 'results_paired_only/RESULTS.json', V2 / 'results_paired_only/PREDICTIONS.json',
                     V2 / 'results_augmented/RESULTS.json', V2 / 'results_augmented/PREDICTIONS.json']:
            files[str(file)] = sha(file)
        manifest = dict(stage='shared_candidate_quality_cpu', files=files,
                        parent_analysis_sha256=sha(V2 / 'ANALYSIS_MANIFEST.json'))
    for file, expected in manifest['files'].items():
        if sha(file) != expected:
            raise RuntimeError(('Frozen input changed', file))
    if not path.exists():
        write(path, manifest)
    print('V3_MANIFEST_VERIFIED', len(manifest['files']), sha(path), flush=True)


def main():
    if (ROOT / 'jobs/COMPLETE.json').exists():
        raise RuntimeError('Already completed')
    seal()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    interpreter = str(ROOT.parents[1] / '.venv/bin/python')
    for mode, extra in (('paired_only', []), ('augmented', ['--supplement-root', str(V2)])):
        write(ROOT / 'jobs/PROGRESS.json', dict(stage=mode, manifest_sha256=sha(ROOT / 'MANIFEST.json')))
        subprocess.run([interpreter, str(ROOT / 'analyze_v3.py'), *extra],
                       env=env, cwd=ROOT, check=True, timeout=900)
    results = read(ROOT / 'results_augmented/RESULTS.json')
    write(ROOT / 'jobs/COMPLETE.json', dict(status='shared_quality_probe_complete',
        paired_states=42, ordinary_candidates=32, new_rollouts=0, new_gpu_feature_passes=0,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        results_paired_sha256=sha(ROOT / 'results_paired_only/RESULTS.json'),
        results_augmented_sha256=sha(ROOT / 'results_augmented/RESULTS.json'),
        primary_conclusion=results['primary_conclusion'],
        rollout_candidate_selection=results['rollout_candidate_selection']))
    write(ROOT / 'jobs/PROGRESS.json', dict(stage='complete'))
    print('V3_COMPLETE', results['rollout_candidate_selection'], flush=True)


if __name__ == '__main__':
    main()
