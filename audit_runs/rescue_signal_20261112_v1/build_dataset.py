"""Freeze observed outcomes; unknown interventions never become negative labels."""
from collections import defaultdict
import hashlib
import itertools
from pathlib import Path

from rescue_common import ROOT, SOURCE, read, write, sha, high_steps, match_prefix


def input_record(plan):
    p = Path(plan['inputs_path'])
    assert sha(p) == plan['inputs_sha256']
    return dict(path=str(p), sha256=plan['inputs_sha256'], dtypes=plan['input_dtypes'],
                input_sha256=plan['input_sha256'])


def main():
    assert not (ROOT / 'SNAPSHOT.json').exists(), 'New data requires a new snapshot/version'
    groups = defaultdict(list)
    sources = {str(SOURCE / 'MANIFEST.json'): sha(SOURCE / 'MANIFEST.json')}
    count = 0
    for p in sorted((SOURCE / 'runs').glob('*/search/episodes/*.json')):
        e = read(p)
        if 'success' not in e:
            continue
        assert e['manifest_sha256'] == sources[str(SOURCE / 'MANIFEST.json')]
        assert e['replans'] == len(e['plans'])
        sources[str(p)] = sha(p)
        count += 1
        c = e['case']
        if c['kind'] == 'fixed' and c['budget'] == 165:
            continue
        e['_file'] = str(p)
        groups[(c['task'], c['scene_id'])].append(e)
    states, labels, windows = {}, [], []
    for (task, scene), episodes in sorted(groups.items()):
        for left, right in itertools.combinations(episodes, 2):
            a, b = high_steps(left['case']), high_steps(right['case'])
            if a < b:
                low, high, extra = left, right, sorted(b-a)
            elif b < a:
                low, high, extra = right, left, sorted(a-b)
            else:
                continue
            index = extra[0]
            assert match_prefix(low, high, index), (task, scene, low['case'], high['case'])
            lp, hp = low['plans'][index], high['plans'][index]
            assert lp['budget'] == 97 and hp['budget'] == 165
            row = dict(task=task, scene=scene, group=f'{task}/{scene}', index=index,
                       extra_high_steps=extra, delta_sr=int(high['success'])-int(low['success']),
                       low_success=low['success'], high_success=high['success'],
                       low_file=low['_file'], high_file=high['_file'],
                       low_total_calls=low['total_layer_calls'], high_total_calls=high['total_layer_calls'],
                       current_inputs_equal=True, preceding_inputs_actions_budgets_equal=True)
            if len(extra) != 1:
                windows.append(row)
                continue
            history = low['plans'][:index]
            key = hashlib.sha256((''.join(p['input_sha256']+p['action_sha256'] for p in history)
                                  + lp['input_sha256']).encode()).hexdigest()[:20]
            state_id = f'{task}_{scene:04d}_p{index:04d}_{key}'
            assert state_id not in states, 'Do not silently multiply one state with repeated labels'
            current = input_record(lp)
            previous = input_record(history[-1]) if history else None
            state = dict(state_id=state_id, task=task, scene=scene, group=row['group'],
                         index=index, current=current, previous=previous,
                         previous_budget=history[-1]['budget'] if history else 0,
                         previous_action=history[-1]['action'] if history else None,
                         input_record_path=low['_file'])
            states[state_id] = state
            for rec in (current, previous):
                if rec:
                    sources[rec['path']] = rec['sha256']
            labels.append(dict(row, state_id=state_id))
    write(ROOT / 'STATES.json', dict(rows=list(states.values()), feature_boundary='Current observation plus executed history; never current completed97/165 action'))
    write(ROOT / 'LABELS.json', dict(rows=labels, window_rows=windows,
                                   target='Observed final-success difference from exactly one differing plan budget, same nominal budgets everywhere else'))
    write(ROOT / 'SNAPSHOT.json', dict(completed_rollouts=count, states=len(states),
          positive=sum(x['delta_sr']>0 for x in labels), ties=sum(x['delta_sr']==0 for x in labels),
          harmful=sum(x['delta_sr']<0 for x in labels), groups=sorted({x['group'] for x in labels}),
          files=sources, retrospective=True, early_stopped_search=True,
          caveat='Outcome-selected scenes, few positives, no independent confirmation; no labels for untested positions'))
    print('SNAPSHOT', count, 'rollouts', len(states), 'single-plan pairs', flush=True)


if __name__ == '__main__':
    main()

