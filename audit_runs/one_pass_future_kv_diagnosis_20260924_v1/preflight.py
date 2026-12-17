import argparse
import hashlib
import json
from pathlib import Path

SOURCE = Path('/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1')
ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    source = json.loads((SOURCE / 'SOURCE_MANIFEST.json').read_text())
    expected = 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'
    assert hashlib.sha256(json.dumps(source['files'], sort_keys=True).encode()).hexdigest() == expected
    for row in source['files']:
        assert sha(SOURCE / row['path']) == row['sha256'], row['path']
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for row in manifest['files']:
        assert sha(ROOT / row['path']) == row['sha256'], row['path']
    original = Path('/share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit/adaptive_refinement_audit/episodes/libero_10_task00_episode000.json')
    assert sha(original) == '87345118cf08a1ee82fc0c24464b026699d51c562f270bbed05f0fb9244236d6'
    assert not Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1').exists()
    if not args.cpu_only:
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        print('CUDA', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
    print('PREFLIGHT PASS: frozen production, diagnostic harness, and /share provenance.', flush=True)


if __name__ == '__main__':
    main()
