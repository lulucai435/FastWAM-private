"""Stage matched historical metadata; never rerun the baseline or a model."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
recovered = json.loads((ROOT / 'audit_runs/timing_e10_e12_e16_20260922/RECOVERED.json').read_text())
matched = recovered['settings']['10']
records = []
for item in matched['episode_inventory']:
    path = Path(item['source'])
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item['sha256']
    episode = json.loads(raw)
    first = episode['replans'][0]
    assert episode['seed'] == 42 and episode['configured_replan_steps'] == 10
    assert episode['action_horizon'] == 32 and episode['n_max'] == 10
    records.append(dict(suite=episode['suite_name'], task=episode['task_id'], episode=episode['episode_id'],
                        initial_state=episode['initial_state'], instruction=episode['task_description'],
                        baseline_success=episode['success'], baseline_plans=len(episode['replans']),
                        bootstrap_normalized_action=first['baseline']['normalized_action'],
                        source_path=str(path), source_sha256=item['sha256'],
                        first_observation=first['observation_file']))
assert len(records) == 36 and sum(r['baseline_success'] for r in records) == 35
first = next(r for r in records if (r['suite'], r['task'], r['episode']) == ('libero_spatial', 0, 0))
observation = Path(first['first_observation'])
if not observation.is_absolute():
    # Episode JSON lives under adaptive_refinement_audit/episodes; saved paths
    # are relative to its parent audit directory (confirmed before copying).
    candidates = [Path(first['source_path']).parent / observation,
                  Path(first['source_path']).parent.parent / observation,
                  Path(first['source_path']).parent.parent.parent / observation]
    matches = [p for p in candidates if p.is_file()]
    assert len(matches) == 1, candidates
    observation = matches[0]
destination = HERE / 'warmup_observation.npz'
if destination.exists():
    assert hashlib.sha256(destination.read_bytes()).digest() == hashlib.sha256(observation.read_bytes()).digest()
else:
    shutil.copy2(observation, destination)
payload = dict(episodes=records, historical_successes=35, historical_planner_calls=558,
               historical_clean_model_seconds=None, reference_plan_ms=83.87,
               warmup=dict(key=['libero_spatial', 0, 0], file=destination.name,
                           sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
with (HERE / 'BASELINE_INPUTS.json').open('x') as stream:
    json.dump(payload, stream, indent=2)
    stream.write('\n')
print(json.dumps(dict(episodes=len(records), successes=35, bootstrap_observation=str(observation))))
