"""Stage only existing metadata/timings and one warm-up input, never run a model."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'previous_action_refinement_20260922_v1'
OUTPUT = Path('/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v3')
assert json.loads((OLD / 'launch_v3/JOB_STATUS.json').read_text())['state'] == 'SUCCEEDED'
assert json.loads((OLD / 'COMPLETION_AUDIT.json').read_text())['recomputed_summary_exactly_matches_worker']
assert (OUTPUT / 'SUMMARY.json').read_bytes() == (OLD / 'RESULT_RECHECK.json').read_bytes()
entries = []
for source, name in ((OLD / 'frozen_v1/BASELINE_INPUTS.json', 'BASELINE_INPUTS.json'),
                     (OLD / 'frozen_v1/warmup_observation.npz', 'warmup_observation.npz'),
                     (OUTPUT / 'SUMMARY.json', 'EXISTING_RESULTS.json'),
                     (OUTPUT / 'runtime.json', 'EXISTING_RUNTIME.json'),
                     (OLD / 'COMPLETION_AUDIT.json', 'EXISTING_COMPLETION_AUDIT.json')):
    target = ROOT / name
    assert not target.exists()
    shutil.copy2(source, target)
    entries.append(dict(file=name, source=str(source), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
(ROOT / 'INPUT_PROVENANCE.json').write_text(json.dumps(entries, indent=2) + '\n')
print(json.dumps(dict(staged=len(entries), baseline_model_calls=0, baseline_environment_episodes=0)))
