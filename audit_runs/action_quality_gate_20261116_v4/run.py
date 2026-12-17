"""Seal and execute fixed raw/scaled pair-quality probes without GPU work."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / 'action_quality_gate_20261116_v3'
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
        files = dict(read(V3 / 'MANIFEST.json')['files'])
        for file in [V3 / 'MANIFEST.json', ROOT / 'PROTOCOL.json', ROOT / 'run.py',
                     ROOT / 'analyze_v4.py', ROOT / 'pair_quality.py', ROOT / 'test_pair_quality.py',
                     ROOT / 'MODEL_DESIGN_ZH.md', ROOT / 'MATH_REVIEW_ZH.md',
                     V3 / 'results_paired_only/RESULTS.json', V3 / 'results_paired_only/PREDICTIONS.json',
                     V3 / 'results_augmented/RESULTS.json', V3 / 'results_augmented/PREDICTIONS.json']:
            files[str(file)] = sha(file)
        manifest = dict(stage='same_quality_pair_supervision_cpu', files=files,
                        parent_manifest_sha256=sha(V3 / 'MANIFEST.json'))
    for file, expected in manifest['files'].items():
        if sha(file) != expected:
            raise RuntimeError(('Frozen input changed', file))
    if not path.exists():
        write(path, manifest)
    print('V4_MANIFEST_VERIFIED', len(manifest['files']), sha(path), flush=True)


def main():
    if (ROOT / 'jobs/COMPLETE.json').exists():
        raise RuntimeError('Already completed')
    seal()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    interpreter = str(ROOT.parents[1] / '.venv/bin/python')
    for mode, extra in (('paired_only', []), ('augmented', ['--supplement-root', str(V2)])):
        write(ROOT / 'jobs/PROGRESS.json', dict(stage=mode, manifest_sha256=sha(ROOT / 'MANIFEST.json')))
        subprocess.run([interpreter, str(ROOT / 'analyze_v4.py'), *extra],
                       env=env, cwd=ROOT, check=True, timeout=1200)
    results = read(ROOT / 'results_augmented/RESULTS.json')
    write(ROOT / 'jobs/COMPLETE.json', dict(status='paired_quality_loss_probe_complete',
        paired_states=42, ordinary_candidates=32, new_rollouts=0, new_gpu_feature_passes=0,
        manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        paired_results_sha256=sha(ROOT / 'results_paired_only/RESULTS.json'),
        augmented_results_sha256=sha(ROOT / 'results_augmented/RESULTS.json'),
        primary_conclusion=results['primary_conclusion'],
        rollout_candidate_selection=results['rollout_candidate_selection']))
    write(ROOT / 'jobs/PROGRESS.json', dict(stage='complete'))
    print('V4_COMPLETE', results['rollout_candidate_selection'], flush=True)


if __name__ == '__main__':
    main()
