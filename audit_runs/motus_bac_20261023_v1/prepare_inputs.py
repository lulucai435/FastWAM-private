import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from job_support import ROOT, sha, dump

base = ROOT.parent / 'action_residual_acs_20261019_v1'
states = {x['id']: x for x in json.loads((base/'INPUTS.json').read_text())['states']}
splits = json.loads((base/'SPLITS.json').read_text())
selected = [('calibration', x['id']) for x in splits['calibration'] if x['task_index'] < 8]
selected += [('evaluation', x['id']) for x in splits['test']]
(ROOT/'inputs').mkdir(exist_ok=True)
records = []
for split, sid in selected:
    s = states[sid]
    assert sha(s['file']) == s['observation_sha256']
    with np.load(s['file'], allow_pickle=False) as z:
        image = ((z['input_image'] + 1.) * .5).astype(np.float32)
        # Use raw dataset instruction, as in the verified native Motus profile.
        # The frozen FastWAM prompt contains its own wrapper and paraphrase.
        instruction = s['instruction']
    assert image.shape == (1, 3, 384, 320) and 0 <= image.min() <= image.max() <= 1
    raw = pq.read_table(s['parquet_path'], columns=['observation.state']).column(0)[s['frame_index']].as_py()
    raw = np.asarray(raw, dtype=np.float32)[None]
    assert raw.shape == (1, 14) and np.isfinite(raw).all()
    p = ROOT/'inputs'/f'state_{sid:03d}.npz'
    np.savez(p, image=image, raw_state=raw, instruction=instruction)
    records.append(dict(id=sid, split=split, task_index=s['task_index'],
                        generalization='seen_task' if s['task_index'] < 8 else 'unseen_task',
                        episode_index=s['episode_index'], phase=s['rollout_phase'],
                        file=str(p), sha256=sha(p), source=s))
cal = [x for x in records if x['split'] == 'calibration']
ev = [x for x in records if x['split'] == 'evaluation']
assert len(cal) == 24 and len(ev) == 36
assert not {x['episode_index'] for x in cal} & {x['episode_index'] for x in ev}
assert sum(x['generalization']=='unseen_task' for x in ev) == 12
dump(ROOT/'INPUTS.json', records)
print('INPUTS_READY', len(cal), len(ev), flush=True)
