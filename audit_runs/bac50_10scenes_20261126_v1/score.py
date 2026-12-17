"""Evaluate one arm across the requested tasks as canonical scenes become available."""
import argparse
import os
import time
import uuid
from common import ARMS, ROOT, cases, episode_path, load_episode, pair_path, protocol, write
from analyze import report
from runner import run_arm


def score(arm, tasks):
    assert tasks and len(set(tasks)) == len(tasks) and set(tasks) <= set(protocol()['tasks'])
    attempt = 'sco_' + uuid.uuid4().hex
    remaining = list(tasks)
    state = ROOT/'jobs/attempts'/f'{attempt}.json'
    while remaining:
        progressed = False
        for task in list(remaining):
            available, finished = [], 0
            for case in cases(task):
                if case['arm'] != arm:
                    continue
                if episode_path(task,case['case_id']).exists():
                    finished += 1
                elif pair_path(task,case['scene_id']).exists():
                    available.append(case['scene_id'])
            if finished == 10:
                for case in cases(task):
                    if case['arm'] == arm:
                        assert load_episode(task,case['case_id']) is not None
                remaining.remove(task)
                continue
            if available:
                write(state,dict(phase='scoring',task=task,arm=arm,scenes=available,remaining=remaining))
                if run_arm(task,available,attempt,arm):
                    os.environ['SR_TASK']=task
                    report()
                    progressed = True
        if remaining and not progressed:
            write(state,dict(phase='waiting_for_scene_or_arm',arm=arm,remaining=remaining))
            time.sleep(30)
    write(state,dict(phase='complete',arm=arm,tasks=tasks,rollouts=10*len(tasks)))
    print('STATIC_ARM_COMPLETE',arm,10*len(tasks),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm',choices=ARMS)
    ap.add_argument('tasks',nargs='+')
    args=ap.parse_args()
    score(args.arm,args.tasks)
