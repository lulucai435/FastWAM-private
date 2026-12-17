"""Initial-state budget labels; untested upgrades never become negative outcomes."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
EVAL = AUDITS / 'first_plan_full120_20261120_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return row['task'] + ':' + row['pair_sha256']


def main():
    cases = read(EVAL / 'CASES.json')['all_scenes']
    outcomes = {}
    # Preserve every actual p1-only outcome, including original-success guards.
    for name in ('low97_rescue_20261112_v2', 'rescue_signal_guards_20261112_v1',
                 'first_plan_full120_20261120_v1'):
        for path in (AUDITS / name).glob('runs/*/search/episodes/*.json'):
            row = read(path)
            budget = [p['layer_calls'] for p in row.get('plans', [])]
            if not budget or budget != [165] + [97] * (len(budget)-1):
                continue
            record = dict(success=row['success'], path=str(path), sha256=sha(path))
            k = key(row)
            if k in outcomes:
                assert outcomes[k]['success'] == record['success'], 'Conflicting repeated outcome'
            outcomes[k] = record
    features = {}
    for state in read(AUDITS / 'rescue_signal_video_qkv_20261114_v1/STATES.json')['rows']:
        if state['index'] != 0:
            continue
        episode = read(state['input_record_path'])
        features[key(episode)] = dict(state_id=state['state_id'], initial_input=state['current'],
            video_features_path=str(AUDITS / 'rescue_signal_video_qkv_20261114_v1/features' / state['state_id'] / 'FEATURES.npz'))
    rows = []
    for spec in cases:
        k = key(spec)
        high = outcomes.get(k)
        low = spec['source_fixed97_success']
        if low:
            category, label = 'low97_sufficient', 0
        elif high is None:
            category, label = 'upgrade_untested', None
        elif high['success']:
            category, label = 'first_upgrade_rescues', 1
        else:
            category, label = 'neither_policy_succeeds', None
        rows.append(dict(scene_key=k, task=spec['task'], scene_id=spec['source_canonical_scene_id'],
            low97_success=low, first_upgrade_success=high['success'] if high else None,
            category=category, primary_binary_label=label,
            benefit_binary_label=(0 if low else (int(high['success']) if high else None)),
            known_harm=bool(low and high and not high['success']),
            source97=spec['source_control'], upgrade_source=high,
            initial_features=features.get(k),
            available_before_first_action=True,
            exclude_from_primary=category in ('neither_policy_succeeds', 'upgrade_untested')))
    counts = {name: sum(r['category'] == name for r in rows) for name in (
        'low97_sufficient', 'first_upgrade_rescues', 'neither_policy_succeeds', 'upgrade_untested')}
    additional = []
    known_keys = {r['scene_key'] for r in rows}
    supplement = read(AUDITS / 'first_plan_rescue_supplement_20261120_v1/results/RESULTS.json')
    for record in supplement['rows']:
        if record['scene_key'] in known_keys:
            continue
        assert record['baseline_success'] is False and record['success'] is True
        episode = read(record['episode_path'])
        additional.append(dict(scene_key=record['scene_key'], task=record['task'],
            source_root=record['source_root'], scene_id=record['source_canonical_scene_id'],
            primary_binary_label=1, low97_success=False, first_upgrade_success=True,
            source97=record['baseline_source'], upgrade_source=dict(path=record['episode_path'], sha256=record['episode_sha256']),
            initial_input=dict(path=episode['plans'][0]['inputs_path'], sha256=episode['plans'][0]['inputs_sha256']),
            cohort='Additional development scenes; not members of the original120 denominator'))
    payload = dict(rows=rows, counts=counts, known_harm_count=sum(r['known_harm'] for r in rows),
        additional_rescued_scenes=additional,
        total_available_rescue_labels=counts['first_upgrade_rescues']+len(additional),
        feature_coverage=dict(video_qkv_scenes=sum(r['initial_features'] is not None for r in rows)),
        label_definition='0: known97 success; 1:97 failure and first165_then97 success',
        primary_scope='Distinguish low-sufficient from first-upgrade-rescuable; both-fail scenes retained separately',
        selection_boundary='Only current observation, proprio, instruction and already computed shared features; no future action or outcome as input',
        deployment_validation='Only original-success scenes actually selected for upgrade require new rollout; predicted97 can reuse unchanged97 trajectory',
        source_cases_sha256=sha(EVAL / 'CASES.json'))
    (ROOT / 'LABELS.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    with (ROOT / 'LABELS.csv').open('w') as stream:
        fields = ['scene_key', 'task', 'scene_id', 'low97_success', 'first_upgrade_success',
                  'category', 'primary_binary_label', 'known_harm']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print('LABELS', counts, 'known_harm', payload['known_harm_count'], 'prefill_features', payload['feature_coverage'])


if __name__ == '__main__':
    main()
