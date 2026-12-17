"""Summarize independent native success decisions for each task and arm."""
import fcntl
import os
from collections import Counter
from common import ARMS, ROOT, cases, episode_path, load_episode, protocol, read, write


def summarize_task(task):
    results = {}
    for case in cases(task):
        path = episode_path(task,case['case_id'])
        if not path.is_file():
            continue
        episode = load_episode(task,case['case_id'],artifacts=False)
        results[str(case['case_id'])] = dict(arm=case['arm'], scene=case['scene_id'],
            pair=episode['pair_sha256'], success=episode['success'], reused=bool(episode.get('reused_from')))
    return results


def report():
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    tasks = protocol()['tasks']
    current = os.environ.get('SR_TASK')
    with (out/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for task in [current] if current in tasks else tasks:
            write(out/f'{task}.json', summarize_task(task))
        counts, successes, reused = Counter(), Counter(), Counter()
        paired_count = paired_bac = paired_full = 0
        for task in tasks:
            path = out/f'{task}.json'
            if not path.exists():
                continue
            pairs = {}
            for r in read(path).values():
                a = r['arm']
                counts[a] += 1
                successes[a] += int(r['success'])
                reused[a] += int(r['reused'])
                pairs.setdefault(r['scene'],{})[a] = r
            for group in pairs.values():
                if len(group) == len(ARMS):
                    assert len({r['pair'] for r in group.values()}) == 1
                    paired_count += 1
                    paired_full += int(group['full300']['success'])
                    paired_bac += int(group['bac75']['success'])
        write(out/'RESULTS.json',dict(target_per_arm=500,completed=dict(counts),
            successes=dict(successes),reused=dict(reused),paired=paired_count,
            paired_success={'full300':paired_full,'bac75':paired_bac}))


if __name__ == '__main__':
    report()
