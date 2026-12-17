"""Pair archived trials. Visual tags describe sampled frames only."""
import csv
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
prior = root.parent / "primitive_low68_shared50_20261201_v1/runs"
dynamic = root.parent / "gripper_dynamic500_20261204_v1/runs"
rows = list(csv.DictReader((root / 'paired500.csv').open()))
assert len(rows) == 500 and len({r['pair_sha256'] for r in rows}) == 500

def save(name, items):
    with (root/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)

def load(path):
    return json.loads(path.read_text())

def audit(row):
    task, scene = row["task"], int(row["scene"])
    entry = dict(task=task, scene=scene, fixed68=int(row["success68"]), full300=int(row["success300"]))
    for arm in ('edge','anticipate','random'):
        p = dynamic/arm/task/'episodes'/f'{scene:04d}.json'
        if p.is_file():
            ep = load(p)
            assert ep['pair_sha256'] == row['pair_sha256']
            entry[arm] = int(ep['success'])
            entry[arm+'_high'] = sum(q['budget']==150 for q in ep['plans'])
        else:
            entry[arm] = entry[arm+'_high'] = None
    return entry

def intervention(row):
    base = Path(row['receipt68'])
    experiment = base.with_name(base.name.replace('fixed68','progress68to97'))
    a, b = load(base), load(experiment)
    assert a['pair_sha256'] == b['pair_sha256'] == row['pair_sha256']
    u, v = [[json.loads(l) for l in Path(r['trace']).read_text().splitlines()] for r in (a,b)]
    high = [j for j,q in enumerate(v) if q['budget']==97]
    assert [i+1 for i in high]==b['plans97']
    first = high[0] if high else len(v)
    assert all(u[j][k]==v[j][k] for j in range(first)
               for k in ('input_sha256','executed_prefix_action_sha256'))
    assert (u[first]['input_sha256']==v[first]['input_sha256']) if high else len(u)==len(v)
    assert all(q['budget']==68 for q in u)
    return dict(task=row['task'],scene=row['scene'],fixed68=int(a['success']),progress97=int(b['success']),
                full300=int(row['success300']),entered=int(b['entered']),plans97_1based=high and b['plans97'] or [],
                matching_prior_plans=first,first_input_match=True if high else None,
                final_detector=b['final_primitive'],baseline_trace=a['trace'],treated_trace=b['trace'])

if __name__ == '__main__':
    trials = [audit(r) for r in rows]
    save("cross_policy.csv",trials)
    changes = [intervention(r) for r in rows if prior in Path(r['receipt68']).parents]
    assert len(changes)==40
    save("local_intervention.csv",changes)
    for task in sorted({r['task'] for r in changes}):
        group=[r for r in changes if r['task']==task]
        print(task, sum(r['entered'] for r in group), Counter((r['fixed68'],r['progress97']) for r in group))
    for task in ('handover_mic','hanging_mug','pick_diverse_bottles','click_alarmclock','turn_switch','open_microwave'):
        g = [r for r in trials if r['task']==task]
        print(task, [sum(r[k] for r in g) for k in ('fixed68','full300','edge','anticipate','random','edge_high','random_high')])
