"""Prepare the already exposed 144-state signal screen; never submit a job."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'dynamic_budget_value_20261103_v1'
PROBE = ROOT.parent / 'world_action_value_probe_20261108_v2'
DESIGN = ROOT.parent / 'world_action_value_pipeline_20261107_v1'
SPLITS = ('train', 'validation')
GATE_IDS = (0, 6, 12, 18, 24, 30, 36, 42, 96)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Never change prepared data after sealing'
    cohort = read(SOURCE / 'COHORT.json')
    metadata = read(SOURCE / 'development_dataset/DATASET.json')
    rows = [dict(row, state_id=f"{row['split']}:{row['id']}")
            for row in cohort['rows'] if row['split'] in SPLITS]
    assert len(rows) == len(metadata['states']) == 144
    assert rows == metadata['states'], 'Input order or identity changed'
    assert {row['id'] for row in rows} == set(range(144))
    assert all(row['previously_used_in_acceleration_development'] for row in rows)
    assert all(row['evaluation_role'] == 'screen' for row in rows)
    task_audit = read(SOURCE / 'TASK_IDENTITY_AUDIT.json')
    names = task_audit['task_names']
    assert all(names[row['task_index']] == row['task_name'] for row in rows)
    split_summary = {}
    for split, count, episodes in (('train', 96, 32), ('validation', 48, 16)):
        part = [row for row in rows if row['split'] == split]
        assert len(part) == count
        groups = {(row['task_name'], row['episode_index']) for row in part}
        assert len(groups) == episodes
        assert len({row['task_name'] for row in part}) == 16
        assert set(Counter((row['task_name'], row['episode_index']) for row in part).values()) == {3}
        split_summary[split] = dict(states=count, tasks=16, episodes=episodes,
            states_per_episode=3, source_split_counts=dict(Counter(row['source_split'] for row in part)),
            task_episodes={task: sorted({row['episode_index'] for row in part if row['task_name'] == task})
                           for task in sorted({row['task_name'] for row in part})})
    intersections = {}
    for field in ('episode_index', 'file', 'observation_sha256', 'initial_noise_seed'):
        left = {row[field] for row in rows if row['split'] == 'train'}
        right = {row[field] for row in rows if row['split'] == 'validation'}
        assert not left.intersection(right), ('Split intersection', field)
        intersections[field] = 0
    for row in rows:
        assert sha(row['file']) == row['observation_sha256'], row['file']
    source_names = (SOURCE / 'COHORT.json', SOURCE / 'development_dataset/DATASET.json',
                    SOURCE / 'TASK_IDENTITY_AUDIT.json', SOURCE / 'TASK_EXPOSURE_CHECK.json')
    source_pins = {str(path): sha(path) for path in source_names}
    dump(ROOT / 'COHORT.json', dict(rows=rows, source_pins=source_pins,
        selection='Exactly historical train96 and validation48 in existing order; no labels used',
        development_only=True, new_blind_test=False,
        test_data_read=False, input_storage='Original NPZ paths and hashes retained; no input copies'))
    dump(ROOT / 'DATA_AUDIT.json', dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        status='read_only_metadata_and_selected_input_hash_audit_passed', source_pins=source_pins,
        selected_states=144, splits=split_summary, train_validation_intersections=intersections,
        original_input_hashes_verified=144, original_noise_preserved=True,
        task_identity='Audited task_index/task_name, never legacy_task_index or arithmetic500 groups',
        development_metadata_matches_cohort_exactly=True, all_states_historically_exposed=True,
        historical_source_test_rows=dict(train=63, validation=21),
        current_test_npz_or_labels_read=False,
        limit='Sparse historical states from exposed episodes; not fresh episodes, unseen tasks, continuous rollout or SR evidence'))
    prior_schedules = read(PROBE / 'SCHEDULES.json')
    bank = {row['name']: row for row in prior_schedules['arms']}
    arms = []
    for name, calls in (('exchange1', 138), ('global50', 165)):
        row = bank[name]
        mask = row['mask']
        assert len(mask) == 10 and all(len(x) == 30 for x in mask)
        assert not any(mask[0]) and not any(mask[1][:3])
        assert sum(not x for part in mask for x in part) == calls == row['calls']
        arms.append(dict(name=name, mask=mask, calls=calls))
    arms.append(dict(name='full', mask=[[False] * 30 for _ in range(10)], calls=300))
    dump(ROOT / 'SCHEDULES.json', dict(arms=arms, source=str(PROBE / 'SCHEDULES.json'),
        source_sha256=sha(PROBE / 'SCHEDULES.json'), fixed_policy_bank=['exchange1', 'global50'],
        full_reference_offline_only=True, prefix_calls_included=33, suffixes_nested=False))
    protocol = dict(schema_version=1, objective='Development screen of world-action interaction as signed computation-value signal',
        execution='One authorized local GPU run; no SCO submission',
        candidate_bank=dict(low='exchange1', high='global50', reference='full'),
        expected_calls=dict(exchange1=138, global50=165, full=300),
        shared_prefix=dict(calls=33, boundary='step1/layer3, zero-based',
            return_contract='Seven continuation items, 11-tensor interaction payload, then baseline payload (h0,r0,h1,r1,clean0)',
            same_prefix_for_all=['low', 'high', 'full', 'probe_off', 'probe_on', 'all control readouts'],
            new_metadata_requires_fresh_GPU_gates=True),
        collection=dict(rows=144, train=96, validation=48, train_tasks=16, validation_tasks=16,
            train_episodes=32, validation_episodes=16, frames_per_episode=3,
            selection='Retain historical split and all selected input/noise bytes',
            inputs_copied=False, development_only=True, historically_exposed=True,
            old_test_data_permitted=False, fresh_episode_confirmation=False,
            features_written_before_candidate_labels=True),
        features=dict(input=14, prefix=19, motion=8, interaction_raw=2, world_raw=2, residual_raw=2,
            interaction='Native-joint minus action-only influence change at layer2, steps0/1; fixed G1 and no-bias FP32 Wo; RMS numerator and residual denominator',
            queries=8, action_keys=32,
            motion_definition='Frozen coarse_motion from exact step0 clean0 using pred0 and scheduler training timestep scale',
            world='Masked current layer2 world V RMS, no action query; denominator1',
            residual='Layer2 step0-to-step1 residual RMS difference and step1 residual RMS',
            unavailable_inputs=['task_id', 'candidate suffix outputs', 'Full actions', 'candidate errors', 'future observations']),
        labels=dict(error='RMSE over first8 normalized actions; RMSE32 auxiliary',
            signed_gain='RMSE8(exchange1, shared-prefix compiled full) - RMSE8(global50, shared-prefix compiled full)',
            preserve_negative_gain=True, same_observation_noise_prefix_and_backend=True,
            full_reference_offline_only=True, old_eager_labels_not_reused=True),
        numeric_gate=dict(rmse32_max=.02, max_abs_max=.25,
            scope='Backend comparisons only; same-backend on/off and replay gates remain exact',
            gate_state_ids=list(GATE_IDS),
            checks=['Actual prefix33 and suffix105/132/267 calls',
                    'One identical shared compiled prefix for every arm',
                    'Readout on/off leaves fixed-budget actions and payload exact',
                    'Plain compiled versus CUDA Graph and repeat replay exact',
                    'Different-input A-B-A exact', 'Original whole-compiled diagnostic on gate states'],
            prior_v2_evidence='V2 smoke passed on eight states, but added baseline metadata changes outputs and must pass new GPU gates'),
        analysis=dict(ridge_alpha_grid=[.01, .1, 1., 10., 100.],
            primary='Increment from the single interaction scalar over common input+prefix+motion controls',
            capacity_matching='Same model family and alpha grid; compare one added interaction/world/residual scalar each',
            methods={'baseline': 41, 'plus_interaction': 42, 'plus_world': 42,
                     'plus_residual': 42, 'interaction_only': 1, 'motion_only': 8},
            baseline_definition='input14 + prefix19 + motion8',
            grouped_cross_validation='Nested leave-one-true-task-out OOF within train only; whole episodes stay together',
            alpha_selection='Inner leave-task CV task-macro MSE; exact ties choose larger alpha',
            outer_threshold='Use inner OOF predictions on the outer-training tasks only; never outer-held task features or labels',
            standardization='Fit within each training fold; never use held-out task or validation to fit means/scales',
            epsilon='max(1e-8,0.01*median(train denominator)); independently fit within every training fold',
            threshold='Nonnegative gain threshold, score > threshold chooses high, ties low; kmax=floor(n*12/27) ensures calibration mean calls <=150 without forcing negative predicted gains',
            validation_role='Calibrate final threshold only; resulting validation quality is development diagnostic, not independent confirmation',
            test_accessed=False, signed_target=True, budget_target=150,
            controls=['Fixed exchange1', 'Fixed global50', 'State-independent mixture',
                      'Common controls', 'Common controls+interaction', 'Common controls+world', 'Common controls+residual'],
            uncertainty='1000 task-then-whole-episode bootstrap replicates; fixed fitted predictions, excludes refit uncertainty',
            random_replicates=1000,
            oracle_and_same_histogram_random='Offline allocation diagnostics only; not an online causal policy',
            failure_policy='Report all prespecified methods; do not expand signal/predictor search after observing validation'),
        claims=dict(predictive_value_validated=False, dynamic_rollout_sr_measured=False,
            current_collection_measures_deployment_latency=False,
            historical_v2_timing='Prior same-MIG smoke only; new metadata/readout deployment overhead needs separate measurement'),
        source_pins={str(path): sha(path) for path in (PROBE / 'MANIFEST.json',
            DESIGN / 'PIPELINE.json', DESIGN / 'SIGNAL_DESIGN.json', DESIGN / 'RUNTIME_DESIGN.json')})
    dump(ROOT / 'PROTOCOL.json', protocol)
    print('PREPARED 144 exposed development inputs; train96/validation48; no test decoding; no GPU or SCO')


if __name__ == '__main__':
    main()
