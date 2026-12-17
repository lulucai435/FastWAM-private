import argparse
import hashlib
import json
from pathlib import Path

SOURCE = Path('/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1')
ASSETS = Path('/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets')
SHARED = Path('/data/code/FastWAM/audit_runs/previous_action_refinement_20260922_v1/frozen_v1')
HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify(cpu_only, assets=True):
    manifest = json.loads((SOURCE / 'SOURCE_MANIFEST.json').read_text())
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'
    for row in manifest['files']:
        assert sha(SOURCE / row['path']) == row['sha256'], row['path']
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    for row in manifest['files']:
        assert sha(HERE / row['path']) == row['sha256'], row['path']
    assert sha(SHARED / 'BASELINE_REPLAY_INPUTS.json') == '1204963f494864a1b50cacea65d2ce0145de56e3d9a9e1245d6e568d9e433b6b'
    original = Path('/share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit/adaptive_refinement_audit/episodes/libero_10_task00_episode000.json')
    assert sha(original) == '87345118cf08a1ee82fc0c24464b026699d51c562f270bbed05f0fb9244236d6'
    if not cpu_only:
        import torch
        import torch._inductor.config as config
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert 'H100' in torch.cuda.get_device_name(0)
        assert not config.emulate_precision_casts
        if assets:
            from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
            for name, expected in dict(PRETRAINED_ASSETS, **{'libero_uncond_2cam224.pt': CHECKPOINT_SHA256,
                    'libero_uncond_2cam224_dataset_stats.json': STATS_SHA256}).items():
                assert sha(ASSETS / name) == expected, name
        print('GPU', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    print('PREFLIGHT_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-only', action='store_true')
    verify(parser.parse_args().cpu_only)
