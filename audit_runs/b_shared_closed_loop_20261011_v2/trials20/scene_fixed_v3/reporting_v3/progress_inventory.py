"""Read-only SCO inventory of completed episodes and canonical dependencies."""
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
tasks = list(yaml.safe_load((ROOT / 'robotwin_root/task_config/_eval_step_limit.yml').read_text()))
result = []
for method in ('Full', 'B_shared_50', 'B_shared_25'):
    for shard in (0, 1):
        cells = []
        for task in tasks[shard::2]:
            for condition in ('demo_clean', 'demo_randomized'):
                scope = ROOT / 'runs/standard/robotwin' / method / task / condition / 'episodes/robotwin' / task / condition
                completed = [i for i in range(20) if (scope / f'{i:04d}.json').is_file()]
                canonical = ROOT / 'pairs/standard/robotwin' / task / condition
                paired = [i for i in range(20) if (canonical / f'{i:04d}.json').is_file()]
                cells.append(dict(task=task, condition=condition, completed=len(completed), canonical=len(paired)))
        incomplete = [c for c in cells if c['completed'] < 20]
        result.append(dict(method=method, shard=shard, completed=sum(c['completed'] for c in cells),
                           first_incomplete=incomplete[0] if incomplete else None,
                           ready_incomplete=[c for c in incomplete if c['canonical'] == 20], cells=cells))
assert sum(r['completed'] for r in result) >= 1296, 'Inventory traversal missed already audited records'
out = ROOT / 'reporting_v3/PROGRESS_INVENTORY.json'
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps([{k:v for k,v in r.items() if k != 'cells'} for r in result]))
