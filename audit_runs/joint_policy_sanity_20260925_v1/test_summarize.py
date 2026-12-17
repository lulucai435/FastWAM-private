"""Synthetic CPU tests only; no experimental policy result is produced."""
import copy

import numpy as np
import pytest

from summarize import EXPECTED, METHODS, render, summarize


@pytest.fixture
def data():
    settings = dict(checkpoint_sha256='a'*64, stats_sha256='b'*64, source_sha256='c'*64,
                    seed=42, action_n=10, action_horizon=32, sigma_shift=5,
                    execution_horizon=10, simulator={'name': 'synthetic'}, video_resolution=[224, 448],
                    num_steps_wait=30, binarize_gripper=True, use_action_ensembler=False,
                    compiled=True, dtype='bfloat16', emulate_precision_casts=False)
    inputs, records = [], []
    for suite, task, episode in sorted(EXPECTED):
        row = dict(suite=suite, task=task, episode=episode, initial_state=[episode], instruction='synthetic')
        inputs.append(copy.deepcopy(row))
        for method in METHODS:
            plan = dict(plan_index=0, prefill_token_counts=[98 if method == 'baseline' else 294],
                        action_cache_token_counts=[98]*10, action_mask_shapes=[[32, 130]]*10,
                        current_cannot_see_future=True, emulate_precision_casts=False,
                        normalized_action=np.full((32, 7), 0.0 if method == 'baseline' else .01).tolist(),
                        observation_sha256='d'*64, proprio_sha256='e'*64,
                        conditioning_sha256='f'*64, action_noise_sha256='0'*64)
            records.append(dict(**copy.deepcopy(row), method=method, complete=True, success=True,
                                termination_reason='success', settings=copy.deepcopy(settings), plans=[plan]))
    return records, inputs, settings


def run(data):
    return summarize(*data, max_success_count_gap=1, max_disagreements=2)


def fail(row):
    row.update(success=False, termination_reason='max_steps')


def test_complete_matching(data):
    result = run(data)
    assert result['overall']['baseline']['successes'] == 36
    assert len(result['per_suite']) == 4 and len(result['per_task']) == 12
    assert result['matched_outcomes']['both_success'] == 36
    assert result['first_plan_action_rmse']['mean'] == pytest.approx(.01)
    assert result['policy_sanity'] == 'PASS'


def test_all_disagreement_categories(data):
    fail(data[0][1])  # baseline only
    fail(data[0][2])  # joint only
    fail(data[0][4]); fail(data[0][5])  # both fail
    result = run(data)
    assert result['matched_outcomes'] == dict(both_success=33, baseline_only=1, joint_only=1, both_fail=1)
    assert result['policy_sanity'] == 'PASS'


def test_equal_sr_but_too_many_disagreements_fails(data):
    for i in (0, 2, 5, 7):
        fail(data[0][i])
    result = run(data)
    assert result['overall']['baseline']['sr'] == result['overall']['joint']['sr']
    assert result['policy_sanity'] == 'FAIL'


def test_two_lost_successes_fail(data):
    fail(data[0][1]); fail(data[0][3])
    assert run(data)['policy_sanity'] == 'FAIL'


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'abort', 'incomplete', 'initial',
                                     'instruction', 'setting', 'no_plans', 'future_keys',
                                     'extra_prefill', 'bad_mask', 'leak', 'casts', 'nan',
                                     'different_observation', 'missing_digest'])
def test_reject_invalid_collection(data, mutation):
    rows = data[0]
    row, plan = rows[1], rows[1]['plans'][0]
    if mutation == 'missing': rows.pop()
    elif mutation == 'duplicate': rows[-1] = copy.deepcopy(rows[1])
    elif mutation == 'abort': row.update(success=False, termination_reason='error')
    elif mutation == 'incomplete': row['complete'] = False
    elif mutation == 'initial': row['initial_state'] = [999]
    elif mutation == 'instruction': row['instruction'] = 'wrong'
    elif mutation == 'setting': row['settings']['execution_horizon'] = 16
    elif mutation == 'no_plans': row['plans'] = []
    elif mutation == 'future_keys': plan['action_cache_token_counts'][0] = 294
    elif mutation == 'extra_prefill': plan['prefill_token_counts'].append(294)
    elif mutation == 'bad_mask': plan['action_mask_shapes'][0] = [32, 326]
    elif mutation == 'leak': plan['current_cannot_see_future'] = False
    elif mutation == 'casts': plan['emulate_precision_casts'] = True
    elif mutation == 'nan': plan['normalized_action'][0][0] = float('nan')
    elif mutation == 'different_observation': plan['observation_sha256'] = '1'*64
    elif mutation == 'missing_digest': plan['action_noise_sha256'] = ''
    with pytest.raises(ValueError):
        run(data)


def test_render_required_sections(data):
    result = run(data)
    report = render(result, dict(current_ms=7.135, joint_ms=9.716, source='synthetic',
                                source_sha256='0'*64, definition='Synthetic test only.'))
    assert 'Policy sanity: PASS' in report
    assert 'Recommended to proceed to KV_future1 vs KV_curr(t+16): YES' in report
    assert 'both_fail=0' in report and 'libero_spatial/task2' in report
    assert '36 matched first-planning states' in report
    assert '7.135 ms' in report and '9.716 ms' in report
