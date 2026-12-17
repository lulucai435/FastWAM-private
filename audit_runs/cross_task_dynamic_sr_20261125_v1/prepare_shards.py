"""Pin the verified single-worker SCO template to this protocol's task assignments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT.parent / 'phase_budget_closed_loop_20261125_v1/jobs/handover_block/plan.json'


def prepare():
    design = json.loads((ROOT/'PROTOCOL.json').read_text())
    base = json.loads(TEMPLATE.read_text())
    shards = design['shards']
    tasks = [task for members in shards.values() for task in members]
    assert set(shards) == {'s0', 's1', 's2', 's3'}
    assert len(tasks) == len(set(tasks)) and set(tasks) == set(design['tasks'])
    for shard, members in shards.items():
        assert members
        plan = dict(base)
        limit = 36000
        plan.update(name=f'fastwam-cross-task-sr-{shard}-20261125-v1',
                    tasks=members, methods=design['arms'], output_root=str(ROOT),
                    command=f'timeout --signal=TERM --kill-after=60s {limit} bash {ROOT}/worker.sh {shard} sco_01',
                    max_running_seconds=limit, scope='Paired closed-loop evaluation across the full task roster with a separate historical and external comparison',
                    episodes=len(members)*design['scenes_per_task']*len(design['arms']))
        plan.pop('authorization', None)
        out = ROOT/'jobs'/shard/'plan.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file():
            assert json.loads(out.read_text()) == plan, f'Conflicting frozen plan for {shard}'
        else:
            out.write_text(json.dumps(plan,indent=2)+'\n')


if __name__ == '__main__':
    prepare()
