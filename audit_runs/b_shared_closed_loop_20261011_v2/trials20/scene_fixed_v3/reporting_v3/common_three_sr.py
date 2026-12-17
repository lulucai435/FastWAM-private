"""SCO-only comparison on the three-way intersection of audited episodes."""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'common_three_20261013_v1'
OUT.mkdir(exist_ok=False)
source = ROOT / 'results/PER_EPISODE_RESULTS.csv'
raw = source.read_bytes()
gate_raw = (ROOT / 'results/COMPLETION.json').read_bytes()
gates = json.loads(gate_raw)
assert all(gates['gates'].values()), 'Use only an audited report'
(OUT / 'INPUT_EPISODES.csv').write_bytes(raw)
(OUT / 'INPUT_COMPLETION.json').write_bytes(gate_raw)
methods = ('Full', 'B_shared_50', 'B_shared_25')
rows = list(csv.DictReader(io.StringIO(raw.decode())))
assert len(rows) == gates['episodes']
tables = {m: {} for m in methods}
for r in rows:
    if r['benchmark'] != 'robotwin':
        continue
    assert r['method'] in methods and r['success'] in ('True', 'False')
    key = (r['suite'], r['task_id'], r['condition'], int(r['episode_id']))
    assert key not in tables[r['method']], ('duplicate', key)
    tables[r['method']][key] = r
common = set.intersection(*(set(tables[m]) for m in methods))
assert common
for key in common:
    reference = tables['Full'][key]
    for method in methods[1:]:
        for field in ('initial_state_or_scene_seed', 'policy_seed', 'checkpoint_sha', 'instruction'):
            assert tables[method][key][field] == reference[field], (key, method, field)
summary = []
for condition in ('demo_clean', 'demo_randomized'):
    keys = sorted(k for k in common if k[2] == condition)
    tasks = sorted({k[1] for k in keys})
    counts = {t: sum(k[1] == t for k in keys) for t in tasks}
    full_success = sum(tables['Full'][k]['success'] == 'True' for k in keys)
    for method in methods:
        success = sum(tables[method][k]['success'] == 'True' for k in keys)
        summary.append(dict(condition=condition, method=method, successes=success,
                            episodes=len(keys), tasks=len(tasks),
                            all_tasks_have_20=all(n == 20 for n in counts.values()),
                            sr_percent=100*success/len(keys),
                            delta_full_pp=100*(success-full_success)/len(keys)))
result = dict(input_sha256=hashlib.sha256(raw).hexdigest(),
              audited_snapshot_episodes=gates['episodes'],
              common_episode_count=len(common),
              scope='Observed three-way intersection only; not all-task benchmark SR',
              summary=summary, identities=[list(k) for k in sorted(common)])
(OUT / 'SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
with (OUT / 'COMMON_SR.csv').open('w') as f:
    writer=csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)
print(json.dumps({k:v for k,v in result.items() if k != 'identities'}), flush=True)
