"""CPU-only checks of already-collected episodes, initial states and raw labels."""
from pathlib import Path

import numpy as np

from common import HERE, read, sha, replay_config


def verify_collected():
    pinned = read(HERE / 'REPLAY_PROVENANCE.json')
    for item in pinned['original_files']:
        assert sha(item['path']) == item['sha256'], item['path']
    assert sha(HERE / 'REPLAY_INPUTS.json') == pinned['inputs_sha256']
    cat = read(HERE / 'REPLAY_INPUTS.json')
    cohort = read(HERE / 'COHORT.json')
    assert cat['cohort_sha256'] == sha(HERE / 'COHORT.json')
    assert (len(cat['episodes']), len(cat['states']), len(cat['transitions'])) == (84, 856, 772)
    tasks = {(r['suite'], r['task']): r for r in cohort['tasks']}
    assert {tuple(e['key']) for e in cat['episodes']} == {(s, t, e) for s, t in tasks for e in range(3)}
    for row in cat['episodes']:
        assert sha(row['file']) == row['sha256']
        ep = read(row['file'])
        s, t, e = row['key']
        assert ep['complete'] and (ep['suite'], ep['task'], ep['episode']) == (s, t, e)
        assert (ep['H'], ep['E'], ep['K'], ep['action_nfe'], ep['seed']) == (32, 16, 4, 10, 42)
        assert np.array_equal(ep['initial_state'], tasks[(s, t)]['initial_states'][e])
        assert row['plans'] == len(ep['plans']) and row['success'] == ep['success']
        expected = [r for r in cat['states'] if r['key'][:3] == row['key']]
        assert [r['key'][3] for r in expected] == list(range(row['plans']))
        for state, plan in zip(expected, ep['plans']):
            assert state['sha256'] == plan['sha256'] and state['env_step'] == plan['env_step']
            assert Path(state['file']).resolve() == (Path(row['file']).parent / plan['file']).resolve()
    for state in cat['states']:
        assert sha(state['file']) == state['sha256']
    seen = set()
    for row in cat['transitions']:
        key = tuple(row['key'])
        assert key not in seen
        seen.add(key)
        p, c = [cat['states'][row[k]] for k in ('previous_state', 'current_state')]
        assert p['key'][:3] == c['key'][:3] and c['key'] == row['key'] and p['key'][3] + 1 == c['key'][3]
        assert c['env_step'] - p['env_step'] == 16 and p['has_next'] and c['has_previous']
        with np.load(p['file'], allow_pickle=False) as old, np.load(c['file'], allow_pickle=False) as new:
            delta = old['normalized_action'][16:32] - new['normalized_action'][:16]
            assert delta.shape == (16, 7) and delta.dtype == np.float32 and np.isfinite(delta).all()
            assert float(np.sqrt(np.mean(delta[:4] ** 2))) == row['k4_rmse']
            assert float(np.sqrt(np.mean(delta ** 2))) == row['full16_rmse']
            assert row['reliable'] == (row['k4_rmse'] < .1)
            for camera in ('image', 'wrist_image'):
                assert np.array_equal(old['frames_' + camera][-1], new['frames_' + camera][0])
    assert seen == {tuple(s['key']) for s in cat['states'] if s['has_previous']}
    cfg = replay_config(pinned['collection_config'], '/tmp/heldout-config-check-no-output')
    assert cfg.EVALUATION.replan_steps == 16 and cfg.EVALUATION.num_inference_steps == 10
    assert cfg.seed == 42 and cfg.EVALUATION.sigma_shift == 5.0 and cfg.EVALUATION.compile_action_infer
    print('HELDOUT_REPLAY_INPUTS_VERIFIED: 84 episodes / 856 states / 772 transitions; no rollout rerun', flush=True)
    return pinned


if __name__ == '__main__':
    verify_collected()
