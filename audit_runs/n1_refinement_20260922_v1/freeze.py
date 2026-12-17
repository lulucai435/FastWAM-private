"""Freeze N1 source, previous-results provenance and the unchanged-input catalog."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
repo = root.parents[1]
target = root / 'frozen_v1'
assert not target.exists(), 'Never overwrite a frozen attempt'
assert not Path('/data/ckpt/FastWAM/audits/20260922_n1_refinement_v1').exists()
target.mkdir()
names = ('run.sh', 'BASELINE_INPUTS.json', 'warmup_observation.npz', 'EXISTING_RESULTS.json',
         'EXISTING_RUNTIME.json', 'EXISTING_COMPLETION_AUDIT.json', 'INPUT_PROVENANCE.json',
         'PROTOCOL.md', 'PLANNED_SUBMISSION.json', 'cpu_tests.xml', 'n1_tests.xml')
sources = [root / n for n in names]
sources += [repo / 'experiments/libero' / n for n in
            ('n1_refinement.py', 'run_n1_refinement.py', 'analyze_n1_refinement.py')]
sources += [repo / 'tests/test_n1_refinement.py']
for source in sources:
    shutil.copy2(source, target / source.name)
files = [dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(target.iterdir())]
manifest = dict(files=files, sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
(target / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(dict(snapshot=str(target), files=len(files), sha256=manifest['sha256'])))
