"""Strict original-path validation before the unchanged frozen audit runs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT.parent / 'video_kv_reuse_20260923_v1/frozen_v1'
SHARED = ROOT.parent / 'previous_action_refinement_20260922_v1/frozen_v1'
SOURCE = ROOT.parent / 'future_prior_e12_pilot_20260921_v1/source_v2'
sys.path.insert(0, str(HARNESS))
from run_video_kv_reuse_audit import verify_manifest

assert verify_manifest(HARNESS) == 'e1390db8bce2c126cd95f17db4dce8f9b6e5f7e918c019d363777a93f8202125'
assert verify_manifest(SHARED) == 'a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20'
assert verify_manifest(SOURCE, 'SOURCE_MANIFEST.json', 'content_sha256') == 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'
episodes = json.loads((SHARED / 'BASELINE_INPUTS.json').read_text())['episodes']
assert len(episodes) == 36
for episode in episodes:
    path = Path(episode['source_path'])
    assert path.is_file(), f'Original source missing: {path}; check /share mount'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == episode['source_sha256'], str(path)
assert not Path('/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v2').exists()
print('PREFLIGHT PASS: all three frozen manifests and all 36 original episode paths/hashes verified; no path remapping.', flush=True)
