"""Resolve collected input receipts and freeze the feature/learning experiment."""
from pathlib import Path
from world_io import read, write, sha, input_arrays

ROOT = Path(__file__).resolve().parent


def main():
    manifest = ROOT / 'MANIFEST.json'
    if manifest.exists():
        for path, digest in read(manifest)['files'].items():
            assert sha(path) == digest, path
        print('FORWARD_MANIFEST_VERIFIED', flush=True)
        return
    cases = read(ROOT / 'CASES.json')
    for row in cases['rows']:
        current = row['current']
        if current['sha256'] is None:
            path = Path(current['path'])
            receipt_path = path.with_suffix('.json')
            receipt = read(receipt_path)
            assert receipt.get('pair_sha256', receipt.get('source_pair_sha256')) == row['pair_sha256']
            digest = sha(path)
            assert digest == receipt['npz_sha256']
            current['sha256'] = digest
            current['input_sha256'] = receipt['input_sha256']
        *_, derived = input_arrays(current)
        current['input_sha256'] = derived
    write(ROOT / 'CASES.json', cases)
    files = {}
    for p in [*ROOT.glob('*.py'), *ROOT.glob('*.json'), ROOT / 'runtime_env.sh']:
        files[str(p)] = sha(p)
    for row in cases['rows']:
        for p in (row['current']['path'], row['pair_path']):
            files[p] = sha(p)
    for relative in ('action_quality_gate_20261115_v1/quality_probe.py',
                     'rescue_signal_video_qkv_20261114_v1/legacy_features.py',
                     'action_residual_acs_20261019_v1/legacy_runtime.py',
                     'action_residual_acs_20261019_v1/model_io.py'):
        p = ROOT.parent / relative
        files[str(p)] = sha(p)
    write(manifest, dict(files=files, states=len(cases['rows']),
        feature_boundary='Initial video prefill, zero action denoising',
        label_counts={str(label):sum(r['label']==label for r in cases['rows']) for label in (0,1,None)}))
    print('FORWARD_MANIFEST_SEALED', sha(manifest), flush=True)


if __name__ == '__main__':
    main()
