"""Freeze the authorized harness and every recorded old-baseline input."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
repo = root.parents[1]
target = root / 'frozen_v1'
assert not target.exists(), 'Never overwrite an immutable attempt'
assert not Path('/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v1').exists()
target.mkdir()
sources = [root / name for name in ('run.sh', 'BASELINE_INPUTS.json', 'BASELINE_REPLAY_INPUTS.json',
           'warmup_observation.npz', 'AUTHORIZATION.md', 'PROTOCOL.md', 'PLANNED_SUBMISSION.json', 'cpu_tests.xml')]
sources += [repo / 'experiments/libero' / name for name in (
    'previous_action_refinement.py', 'run_previous_action_refinement.py', 'analyze_previous_action_refinement.py')]
sources += [repo / 'tests/test_previous_action_refinement.py']
for source in sources:
    shutil.copy2(source, target / source.name)
shutil.copytree(root / 'replay_observations', target / 'replay_observations')
files = [dict(path=str(path.relative_to(target)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
         for path in sorted(target.rglob('*')) if path.is_file()]
manifest = dict(files=files, sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
(target / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(dict(snapshot=str(target), files=len(files), sha256=manifest['sha256'])))
