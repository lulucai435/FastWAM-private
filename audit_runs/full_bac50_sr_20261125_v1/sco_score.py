"""Score the BAC arm when each frozen ACS97 evaluation scene becomes available."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from uuid import uuid4

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT/'closed_loop'))
from analyze import report
from common import cases, episode_path, load_episode, pair_path, protocol, write
from prepare import main as prepare
from runner import run_task


def scan_tasks():
    pending = {}
    published = completed = 0
    for task in protocol()['tasks']:
        available = []
        for case in cases(task):
            if case['arm'] != 'bac75':
                continue
            scene = case['scene_id']
            issued = pair_path(task,scene).is_file()
            saved = episode_path(task,case['case_id']).is_file()
            if saved and not issued:
                raise ValueError(f'Unpaired BAC receipt for {task}/{scene}')
            completed += saved
            published += issued
            if issued and not saved:
                available.append(scene)
        if available:
            pending[task] = available
    return pending, published, completed


def score(job):
    prepare(preflight=False)
    target = len(protocol()['tasks']) * protocol()['scenes_per_task']
    assert target == 100
    attempt = f'{job.name}_{uuid4().hex[:12]}'
    def status(phase, published, completed, **fields):
        write(job/'STATUS.json', dict(updated=datetime.now(timezone.utc).isoformat(),
              phase=phase, arm='bac75', published=published, completed=completed, target=target, **fields))

    while True:
        pending, published, completed = scan_tasks()
        if completed == target:
            for task in protocol()['tasks']:
                for case in cases(task):
                    if case['arm'] == 'bac75':
                        assert load_episode(task,case['case_id']) is not None
            report()
            status('complete', published, completed)
            return
        if not pending:
            status('waiting_for_source_pairs', published, completed)
            time.sleep(60)
            continue
        progressed = False
        for task, scenes in pending.items():
            status('rollout', published, completed, task=task, scenes=scenes)
            try:
                finished = run_task(task, scenes, attempt, arms=('bac75',))
            except Exception as error:
                status('failed', published, completed, task=task, scenes=scenes, error=repr(error))
                raise
            if finished:
                completed += len(scenes)
                progressed = True
        if not progressed:
            time.sleep(60)


if __name__ == '__main__':
    score(Path(sys.argv[1]))
