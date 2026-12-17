"""Freeze held-out observations and original executed-policy labels after collection."""
import argparse
from pathlib import Path

import numpy as np

from common import HERE, COLLECTION_SOURCE, FEATURE_SOURCE, FEATURE_SHA, SEEDS, module, read, save, sha


def build(output):
    cohort = read(HERE / 'COHORT.json')
    tasks = {(r['suite'], r['task']): r for r in cohort['tasks']}
    expected = {(s, t, e) for s, t in tasks for e in range(3)}
    tail = module('locked_tail_definition', COLLECTION_SOURCE / 'experiments/libero/audit_future_prior_inputs.py').tail_errors
    episodes, states, transitions, seen = [], [], [], set()
    for path in sorted((output / 'collection/future_prior_e16').glob('*/task*/episode*/episode.json')):
        ep = read(path)
        key = ep['suite'], ep['task'], ep['episode']
        assert key in expected and key not in seen
        seen.add(key)
        task = tasks[key[:2]]
        assert ep['complete'] and ep['schema'] == 'future-prior-e16-v1'
        assert (ep['H'], ep['E'], ep['K'], ep['action_nfe'], ep['seed']) == (32, 16, 4, 10, 42)
        assert np.array_equal(np.asarray(ep['initial_state']), np.asarray(task['initial_states'][key[2]]))
        assert ep['plans'] and ep['transitions'] == len(ep['plans']) - 1
        previous = None
        for index, record in enumerate(ep['plans']):
            assert record['index'] == index and record['action_nfe'] == 10 and record['start_sigma'] == 1
            assert record['has_next_replan'] == (index < len(ep['plans']) - 1)
            file = path.parent / record['file']
            assert file.parent.resolve() == path.parent.resolve() and sha(file) == record['sha256']
            with np.load(file, allow_pickle=False) as data:
                action = data['normalized_action'].copy()
                assert action.shape == (32, 7) and action.dtype == np.float32 and np.isfinite(action).all()
                n = record['num_actions_executed']
                assert 0 < n <= 16 and (not record['has_next_replan'] or n == 16)
                assert np.array_equal(data['executed_actions'], data['execution_action'][:n])
                frames = {c: data['frames_' + c].copy() for c in ('image', 'wrist_image')}
                assert data['frame_offsets'].tolist() == list(range(0, n + 1, 4))
                for f in frames.values():
                    assert f.shape == (len(data['frame_offsets']), 256, 256, 3) and f.dtype == np.uint8
                if previous is not None:
                    old, oldrecord, oldframes, oldid = previous
                    assert record['env_step'] - oldrecord['env_step'] == 16
                    assert all(np.array_equal(oldframes[c][-1], frames[c][0]) for c in frames)
                    k4, full16 = tail(old, action, 16)
                    transitions.append(dict(key=[*key, index], previous_state=oldid, current_state=len(states),
                        k4_rmse=k4, full16_rmse=full16, reliable=k4 < .1, episode_success=ep['success']))
                previous = action, record, frames, len(states)
            states.append(dict(id=len(states), key=[*key, index], instruction=ep['instruction'],
                file=str(file), sha256=record['sha256'], env_step=record['env_step'],
                has_previous=index > 0, has_next=record['has_next_replan']))
        episodes.append(dict(key=list(key), success=ep['success'], plans=len(ep['plans']),
            file=str(path), sha256=sha(path)))
    assert seen == expected and len(episodes) == 84 and len(states) - len(transitions) == 84
    pool = output / 'collection/.worker_pool'
    assert (pool / 'failed_tasks.txt').read_text().strip() == ''
    assert (pool / 'pending_tasks.txt').read_text().strip() == ''
    value = dict(schema='heldout-inputs-v1', episodes=episodes, states=states, transitions=transitions,
        cohort_sha256=sha(HERE / 'COHORT.json'), production_source=str(FEATURE_SOURCE),
        production_source_sha256=FEATURE_SHA, seeds=list(SEEDS),
        tail_definition_sha256=sha(COLLECTION_SOURCE / 'experiments/libero/audit_future_prior_inputs.py'))
    save(output / 'INPUTS.json', value)
    print('HELDOUT_COLLECTION_VERIFIED', len(episodes), len(states), len(transitions), flush=True)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
