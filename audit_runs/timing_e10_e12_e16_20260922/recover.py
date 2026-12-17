"""Read-only recovery of matched rollout counts; no model or simulator execution."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOTS = {
    10: [Path('/share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit'),
         Path('/share/L202500128/ckpt/FastWAM/audits/20260912_followup_v1/expansion')],
    12: [Path('/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/collection')],
    16: [Path('/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/collection')],
}
SUITES = ['libero_10', 'libero_goal', 'libero_object', 'libero_spatial']
EXPECTED = {(s, t, e) for s in SUITES for t in range(3) for e in range(3)}


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def recover():
    output = {'kind': 'historical_counts_not_timing_benchmark', 'settings': {},
              'normal_timing_availability': 'not logged separately; null is not zero'}
    initial_states = {}
    for execution, roots in ROOTS.items():
        rows, excluded, task_durations = {}, [], []
        for root in roots:
            pattern = ('adaptive_refinement_audit/episodes/*.json' if execution == 10
                       else f'future_prior_e{execution}/*/task*/episode*/episode.json')
            for path in sorted(root.glob(pattern)):
                obj, digest = load(path)
                if execution == 10:
                    key = (obj['suite_name'], obj['task_id'], obj['episode_id'])
                    plans = obj['replans']
                    assert (obj['action_horizon'], obj['n_max'], obj['configured_replan_steps']) == (32, 10, 10)
                    assert all((p['baseline']['requested_nfe'], p['baseline']['actual_nfe'],
                                p['baseline']['start_sigma']) == (10, 10, 1) for p in plans)
                    nfe = sum(p['baseline']['actual_nfe'] for p in plans)
                else:
                    key = (obj['suite'], obj['task'], obj['episode'])
                    plans = obj['plans']
                    assert obj['complete'] and (obj['H'], obj['E'], obj['action_nfe']) == (32, execution, 10)
                    assert all(p['action_nfe'] == 10 and p['start_sigma'] == 1 for p in plans)
                    nfe = sum(p['action_nfe'] for p in plans)
                row = dict(key=list(key), success=obj['success'], planner_calls=len(plans),
                           normal_action_nfe=nfe,
                           executed_actions=sum(p['num_actions_executed'] for p in plans),
                           source=str(path), sha256=digest)
                if key not in EXPECTED:
                    excluded.append(row)
                    continue
                assert key not in rows, f'Duplicate {execution}: {key}'
                rows[key] = row
                state = obj['initial_state']
                if key in initial_states:
                    assert state == initial_states[key], f'Unmatched initial state {key}'
                initial_states[key] = state
            for path in sorted(root.glob('libero_*/gpu*_task*_results.json')):
                obj, digest = load(path)
                task_durations.append(dict(source=str(path), sha256=digest,
                                           duration_seconds=obj['duration'],
                                           episodes=obj['total_episodes']))
        assert set(rows) == EXPECTED, (execution, EXPECTED - set(rows))
        rows = [rows[key] for key in sorted(rows)]
        calls = sum(r['planner_calls'] for r in rows)
        output['settings'][str(execution)] = dict(
            successes=sum(r['success'] for r in rows), episodes=len(rows),
            planner_calls=calls, planner_calls_per_episode=calls / len(rows),
            normal_action_nfe=sum(r['normal_action_nfe'] for r in rows),
            executed_control_actions=sum(r['executed_actions'] for r in rows),
            normal_model_seconds=None, environment_step_seconds=None,
            normal_rollout_wall_seconds=None, episode_inventory=rows, excluded=excluded,
            contaminated_task_durations=task_durations,
            contaminated_task_seconds=sum(r['duration_seconds'] for r in task_durations),
            contamination='Synchronous audit work, setup/reset, output/video I/O, possible first-call compilation; E10 also includes the excluded ep3. NOT normal rollout time.')
    base = output['settings']['10']
    for execution in (12, 16):
        row = output['settings'][str(execution)]
        row['vs_e10'] = dict(planner_call_reduction=1 - row['planner_calls'] / base['planner_calls'],
                             action_nfe_reduction=1 - row['normal_action_nfe'] / base['normal_action_nfe'],
                             measured_model_time_reduction=None, measured_rollout_time_reduction=None)
    output['identical_initial_states_verified'] = True
    return output


if __name__ == '__main__':
    result = recover()
    (HERE / 'RECOVERED.json').write_text(json.dumps(result, indent=2) + '\n')
    for setting, row in result['settings'].items():
        print(setting, {k: v for k, v in row.items() if k not in
                        ('episode_inventory', 'excluded', 'contaminated_task_durations')})
