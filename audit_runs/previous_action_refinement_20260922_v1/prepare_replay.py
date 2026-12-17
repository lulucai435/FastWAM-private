"""Stage only the 558 recorded E10 inputs; no simulator or model calls."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
baseline_path = HERE / 'BASELINE_INPUTS.json'
baseline = json.loads(baseline_path.read_text())
destination = HERE / 'replay_observations'
destination.mkdir(exist_ok=False)
rows = []
for episode in baseline['episodes']:
    source = Path(episode['source_path'])
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == episode['source_sha256']
    data = json.loads(raw)
    assert len(data['replans']) == episode['baseline_plans']
    for index, plan in enumerate(data['replans']):
        observation = Path(plan['observation_file'])
        candidates = [observation] if observation.is_absolute() else [
            source.parent / observation, source.parent.parent / observation,
            source.parent.parent.parent / observation]
        matches = [p for p in candidates if p.is_file()]
        assert len(matches) == 1
        target = destination / f'{len(rows):04d}.npz'
        shutil.copy2(matches[0], target)
        rows.append(dict(key=[episode['suite'], episode['task'], episode['episode'], index],
                         instruction=episode['instruction'], env_step=plan['env_step'],
                         observation_file=str(target.relative_to(HERE)),
                         observation_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         source_episode_sha256=episode['source_sha256'],
                         expected=plan['baseline']))
assert len(rows) == 558
with (HERE / 'BASELINE_REPLAY_INPUTS.json').open('x') as stream:
    json.dump(dict(baseline_inputs_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                   states=rows, environment_steps=0, expected_action_nfe=5580), stream, indent=2)
print(json.dumps(dict(states=len(rows), bytes=sum(p.stat().st_size for p in destination.iterdir()))))
