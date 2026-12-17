"""Freeze the authorized benchmark scripts and validate the four saved inputs."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

root = Path(__file__).resolve().parent
target = root / 'frozen_v1'
assert not target.exists(), 'Do not overwrite a frozen attempt'
assert not Path('/data/ckpt/FastWAM/audits/20260922_timing_e10_e12_e16_v1').exists()
inputs = []
collection = Path('/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/collection/future_prior_e12')
for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
    episode = collection / suite / 'task00/episode000/episode.json'
    meta = json.loads(episode.read_text())
    plan = meta['plans'][0]
    archive = episode.parent / plan['file']
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest == plan['sha256']
    assert (meta['H'], meta['E'], meta['action_nfe'], meta['seed']) == (32, 12, 10, 42)
    with np.load(archive, allow_pickle=False) as data:
        assert data['frame_offsets'].tolist() == [0, 4, 8, 12]
        assert data['execution_action'].shape == (32, 7)
        assert data['raw_proprio'].shape == (8,)
        assert data['frames_image'].shape == (4, 256, 256, 3)
        assert data['frames_wrist_image'].shape == (4, 256, 256, 3)
    inputs.append(dict(suite=suite, path=str(archive), sha256=digest,
                       episode_sha256=hashlib.sha256(episode.read_bytes()).hexdigest()))
target.mkdir()
files = []
for name in ('benchmark.py', 'run.sh'):
    shutil.copy2(root / name, target / name)
    files.append(dict(path=name, sha256=hashlib.sha256((target / name).read_bytes()).hexdigest()))
manifest = dict(files=files, inputs=inputs)
manifest['sha256'] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
(target / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
