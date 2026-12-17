"""Seal completed evidence, run both fixed analyses, and record their outcome."""
import os
from pathlib import Path
import subprocess
from run_common import ROOT, read, write, sha, verify


def seal():
    target = ROOT / 'ANALYSIS_MANIFEST.json'
    if target.exists():
        return verify(target)
    collected = read(ROOT / 'features_supplement/COMPLETE.json')
    cases = read(ROOT / 'SUPPLEMENT_CASES.json')
    if collected['states'] != len(cases['rows']) or len(collected['receipts']) != len(cases['rows']):
        raise RuntimeError('Supplement collection incomplete')
    files = dict(read(ROOT / 'MANIFEST.json')['files'])
    for name in ('MANIFEST.json', 'ANALYSIS_PROTOCOL.json', 'ANALYSIS_DESIGN_ZH.md',
                 'analyze_v2.py', 'test_analysis_v2.py', 'execute_analysis.py',
                 'features_supplement/COMPLETE.json'):
        files[str(ROOT / name)] = sha(ROOT / name)
    old = ROOT.parent / 'action_quality_gate_20261115_v1'
    files[str(old / 'results/RESULTS.json')] = sha(old / 'results/RESULTS.json')
    for root, case_file, directory in ((old, 'CASES.json', 'features'),
                                       (ROOT, 'SUPPLEMENT_CASES.json', 'features_supplement')):
        for row in read(root / case_file)['rows']:
            folder = root / directory / row['state_id']
            receipt_path = folder / 'COMPLETE.json'
            receipt = read(receipt_path)
            if root == ROOT and sha(receipt_path) != collected['receipts'][str(receipt_path)]:
                raise RuntimeError('Supplement completion receipt changed')
            for filename, expected in (('FEATURES.npz', receipt['features_sha256']),
                                       ('METADATA.json', receipt['metadata_sha256'])):
                path = folder / filename
                if sha(path) != expected:
                    raise RuntimeError(('Feature artifact changed', str(path)))
                files[str(path)] = expected
            files[str(receipt_path)] = sha(receipt_path)
            runtime = receipt['runtime_path']
            if sha(runtime) != receipt['runtime_sha256']:
                raise RuntimeError('Runtime metadata changed')
            files[runtime] = receipt['runtime_sha256']
    for path, digest in files.items():
        if sha(path) != digest:
            raise RuntimeError(('Sealed dependency changed', path))
    manifest = dict(stage='complete_feature_offline_analysis', files=files,
        collection_manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        supplemental_candidates=len(cases['rows']),
        model_selection='Predeclared world/prefix/phase augmented priority; no tuning on observed results')
    write(target, manifest)
    print('ANALYSIS_SEALED', len(files), sha(target), flush=True)
    return manifest


def main():
    if (ROOT / 'jobs/COMPLETE.json').exists():
        raise RuntimeError('Analysis already completed')
    seal()
    interpreter = str(ROOT.parents[1] / '.venv/bin/python')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    for mode, extra in (('paired_only', []), ('augmented', ['--supplement-root', str(ROOT)])):
        write(ROOT / 'jobs/ANALYSIS_PROGRESS.json', dict(stage=mode,
              manifest_sha256=sha(ROOT / 'ANALYSIS_MANIFEST.json')))
        subprocess.run([interpreter, str(ROOT / 'analyze_v2.py'), *extra],
                       env=env, cwd=ROOT, check=True, timeout=900)
    results = read(ROOT / 'results_augmented/RESULTS.json')
    write(ROOT / 'jobs/COMPLETE.json', dict(status='offline_second_probe_complete',
        supplemental_candidates=32, paired_states=42, new_rollouts=0,
        analysis_manifest_sha256=sha(ROOT / 'ANALYSIS_MANIFEST.json'),
        paired_results_sha256=sha(ROOT / 'results_paired_only/RESULTS.json'),
        augmented_results_sha256=sha(ROOT / 'results_augmented/RESULTS.json'),
        primary_conclusion=results['primary_conclusion'],
        rollout_candidate_selection=results['rollout_candidate_selection']))
    write(ROOT / 'jobs/ANALYSIS_PROGRESS.json', dict(stage='complete'))
    print('QUALITY_V2_COMPLETE', results['rollout_candidate_selection'], flush=True)


if __name__ == '__main__':
    main()
