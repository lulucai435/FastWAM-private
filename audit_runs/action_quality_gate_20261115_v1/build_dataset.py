"""Audit immutable single-plan interventions before learning candidate quality.

This script performs no model inference and creates no success labels. It
checks the two recorded candidate actions and their observed continuations.
The old observations/actions establish a replay-matched prefix; they are not
serialized snapshots of every hidden simulator variable.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'rescue_signal_video_action_20261114_v1'


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(None)
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pin(path, pins, expected=None):
    path = Path(path).resolve()
    actual = sha(str(path))
    if expected is not None:
        assert actual == expected, ('Source hash mismatch', str(path))
    if str(path) in pins:
        assert pins[str(path)] == actual
    pins[str(path)] = actual
    return actual


def expected_budget(case, index):
    if case['kind'] == 'fixed':
        return case['budget']
    assert case['kind'] == 'window'
    return 165 if case['start'] <= index < case['start'] + case['width'] else 97


def planned_high_steps(case):
    if case['kind'] == 'fixed':
        assert case['budget'] == 97, 'Fixed165 has no single finite intervention'
        return set()
    assert case['kind'] == 'window'
    return set(range(case['start'], case['start'] + case['width']))


def episode(path, pins, snapshot):
    path = Path(path)
    pin(path, pins, snapshot[str(path)])
    record = read(path)
    source_root = path.parents[4]
    manifest = source_root / 'MANIFEST.json'
    pin(manifest, pins, record['manifest_sha256'])
    frozen = read(manifest)['files']
    for name in ('common.py', 'sr_adapter.py', 'budget_router.py',
                 'SCHEDULES.json', 'CASES.json', 'PROTOCOL.json'):
        file = source_root / name
        pin(file, pins, frozen[str(file)])
    schedules = read(source_root / 'SCHEDULES.json')
    masks = {arm['calls']: arm for arm in schedules['arms']}
    assert record['schedules_sha256'] == sha(str(source_root / 'SCHEDULES.json'))
    assert record['controller'] == 'predeclared_plan_index_window'
    assert (record['H'], record['N'], record['replan_steps']) == (32, 10, 8)
    assert type(record['success']) is bool
    assert record['replans'] == len(record['plans']) > 0
    assert record['steps'] <= record['step_limit']
    case = record['case']
    assert read(source_root / 'CASES.json')['tasks'][record['task']][record['episode_id']] == case
    assert record['canonical_scene_id'] == case['scene_id']
    pin(record['pair_path'], pins, record['pair_sha256'])
    pair = read(record['pair_path'])
    assert record['scene_seed'] == pair['scene_seed']
    pin(record['video_path'], pins, record['video_sha256'])
    for file, digest in record['runtime_files'].items():
        pin(file, pins, digest)
    for index, plan in enumerate(record['plans']):
        assert plan['planning_index'] == plan['plan_index'] == index
        budget = plan['budget']
        assert budget == expected_budget(case, index)
        assert plan['layer_calls'] == budget
        assert plan['shadow_extra_layer_calls'] == 0
        assert plan['mask_sha256'] == masks[budget]['mask_sha256']
        pin(plan['warmup_gate_path'], pins, plan['warmup_gate_sha256'])
        assert read(plan['warmup_gate_path'])['passed']
    config_path = path.parents[1] / 'config.json'
    pin(config_path, pins)
    config = read(config_path)
    assert (config['action_horizon'], config['num_inference_steps'],
            config['replan_steps'], config['sigma_shift'], config['seed']) == (32, 10, 8, 5., 42)
    return record, config


def candidate(record, path, index, pins):
    plan = record['plans'][index]
    input_path = Path(plan['inputs_path'])
    pin(input_path, pins, plan['inputs_sha256'])
    with np.load(input_path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key].copy() for key in loaded.files}
    assert set(arrays) == {'input_image', 'proprio', 'action', 'prompt', 'seed'}
    assert arrays['input_image'].shape == (1, 3, 384, 320)
    assert arrays['proprio'].shape == (1, 14)
    assert arrays['action'].shape == (32, 14)
    assert all(arrays[key].dtype == np.float32 for key in ('input_image', 'proprio', 'action'))
    assert int(arrays['seed']) == 42
    assert all(np.isfinite(arrays[key]).all() for key in ('input_image', 'proprio', 'action'))
    action_hash = hashlib.sha256(arrays['action'].tobytes()).hexdigest()
    assert action_hash == plan['action_sha256']
    assert np.array_equal(arrays['action'], np.asarray(plan['action'], dtype=np.float32))
    assert np.array_equal(arrays['proprio'], np.asarray(plan['proprio'], dtype=np.float32))
    input_hash = hashlib.sha256(arrays['input_image'].tobytes() + arrays['proprio'].tobytes()
                               + str(arrays['prompt']).encode()).hexdigest()
    assert input_hash == plan['input_sha256']
    descriptor = dict(path=str(input_path), sha256=plan['inputs_sha256'],
                      dtypes=plan['input_dtypes'], input_sha256=input_hash)
    result = dict(episode_path=str(path), episode_sha256=sha(str(path)), plan_index=index,
                  input_path=str(input_path), input_sha256=plan['inputs_sha256'],
                  input_payload_sha256=input_hash, action_sha256=action_hash,
                  action=arrays['action'].tolist(), success=record['success'], budget=plan['budget'],
                  action_coordinates='Normalized model output before deploy_policy._denormalize_action',
                  action_shape=[32, 14], executed_action_prefix=8,
                  remaining_environment_steps=record['step_limit'] - 8 * index,
                  continuation_budget=97, final_steps=record['steps'],
                  final_replans=record['replans'])
    return result, descriptor, arrays


def build():
    pins = {}
    source_manifest = read(SOURCE / 'MANIFEST.json')['files']
    pin(SOURCE / 'MANIFEST.json', pins)
    for name in ('STATES.json', 'LABELS.json', 'SNAPSHOT.json'):
        file = SOURCE / name
        pin(file, pins, source_manifest[str(file)])
    labels = read(SOURCE / 'LABELS.json')
    states = {row['state_id']: row for row in read(SOURCE / 'STATES.json')['rows']}
    snapshot = read(SOURCE / 'SNAPSHOT.json')['files']
    rows = []
    for label in labels['rows']:
        sid, index = label['state_id'], label['index']
        state = states[sid]
        low, lc = episode(label['low_file'], pins, snapshot)
        high, hc = episode(label['high_file'], pins, snapshot)
        assert index < min(len(low['plans']), len(high['plans']))
        for key in ('task', 'canonical_scene_id', 'scene_seed', 'pair_path', 'pair_sha256',
                    'step_limit', 'H', 'N', 'replan_steps'):
            assert low[key] == high[key], (sid, key)
        for key in ('ckpt_setting', 'dataset_stats_path', 'sim_cfg_path', 'sim_task', 'seed',
                    'mixed_precision', 'action_horizon', 'num_inference_steps', 'replan_steps',
                    'sigma_shift', 'text_cfg_scale', 'negative_prompt', 'rand_device', 'tiled'):
            assert lc[key] == hc[key], (sid, key)
        assert low['task'] == label['task'] and low['canonical_scene_id'] == label['scene']
        assert (low['success'], high['success']) == (label['low_success'], label['high_success'])
        assert int(high['success']) - int(low['success']) == label['delta_sr']
        assert planned_high_steps(high['case']) - planned_high_steps(low['case']) == {index}
        assert not (planned_high_steps(low['case']) - planned_high_steps(high['case']))
        assert label['extra_high_steps'] == [index]
        # Check planned continuation, not just the finite observed suffix: a
        # successful branch could otherwise end before a later scheduled boost.
        for record in (low, high):
            assert not any(j > index for j in planned_high_steps(record['case']))
            assert all(p['budget'] == 97 for p in record['plans'][index + 1:])
        for j in range(index):
            for key in ('input_sha256', 'action_sha256', 'budget', 'mask_sha256'):
                assert low['plans'][j][key] == high['plans'][j][key], (sid, j, key)
        lo, current, la = candidate(low, label['low_file'], index, pins)
        hi, high_current, ha = candidate(high, label['high_file'], index, pins)
        assert (lo['budget'], hi['budget']) == (97, 165)
        for key in ('input_image', 'proprio', 'prompt', 'seed'):
            assert np.array_equal(la[key], ha[key]), (sid, key)
        assert current == state['current']
        assert current['input_sha256'] == high_current['input_sha256']
        assert current['dtypes'] == high_current['dtypes']
        if index:
            previous = low['plans'][index - 1]
            assert state['previous_budget'] == previous['budget']
            pin(state['previous']['path'], pins, state['previous']['sha256'])
        prefix = low['plans'][:index]
        history_material = ''.join(p['input_sha256'] + p['action_sha256'] for p in prefix)
        key = hashlib.sha256((history_material + current['input_sha256']).encode()).hexdigest()[:20]
        assert sid == f"{label['task']}_{label['scene']:04d}_p{index:04d}_{key}"
        if lo['action_sha256'] == hi['action_sha256']:
            assert label['delta_sr'] == 0, 'Identical candidate with divergent result needs investigation'
        outcome = {(False, False): 'both_fail', (False, True): 'rescue',
                   (True, False): 'harm', (True, True): 'both_succeed'}[low['success'], high['success']]
        rows.append(dict(state_id=sid, task=label['task'], scene=label['scene'], group=label['group'],
                         index=index, low_success=low['success'], high_success=high['success'],
                         delta_sr=label['delta_sr'], outcome=outcome, primary_eligible=True,
                         estimand='current_candidate_then_fixed97_until_success_or_common_step_limit',
                         history_valid=index > 0, previous_budget=state['previous_budget'] if index else None,
                         prefix_has_high=any(p['budget'] == 165 for p in prefix),
                         prefix_budget_sequence=[p['budget'] for p in prefix],
                         prefix_observation_action_sha256=hashlib.sha256(history_material.encode()).hexdigest(),
                         current=current, previous=state['previous'],
                         input_path=current['path'], input_sha256=current['sha256'],
                         input_payload_sha256=current['input_sha256'], scene_seed=low['scene_seed'],
                         low=lo, high=hi, reference_low=lo, reference_high=hi,
                         low_action_path=lo['input_path'], high_action_path=hi['input_path'],
                         low_file=label['low_file'], high_file=label['high_file'],
                         checks=dict(current_arrays_equal=True, prefix_observation_action_budget_equal=True,
                                     canonical_scene_and_rng_protocol_equal=True,
                                     continuation_planned_and_observed_fixed97=True,
                                     source_action_npz_episode_hash_exact=True,
                                     source_runtime_warmup_passed=True,
                                     full_simulator_checkpoint_available=False)))
    assert len(rows) == len(states) == 42
    assert len({r['state_id'] for r in rows}) == 42
    summary = dict(states=len(rows), scene_groups=len({r['group'] for r in rows}),
                   tasks=len({r['task'] for r in rows}), outcome_counts=dict(Counter(r['outcome'] for r in rows)),
                   history_states=sum(r['history_valid'] for r in rows),
                   history_outcome_counts=dict(Counter(r['outcome'] for r in rows if r['history_valid'])),
                   shared_high_prefix_states=sum(r['prefix_has_high'] for r in rows),
                   excluded_multi_plan_windows=len(labels['window_rows']))
    return dict(schema='action_quality_candidates_v1', rows=rows, summary=summary,
                source_files=dict(sorted(pins.items())),
                target='Observed final success after executing the candidate first8 actions, then fixed97',
                model_inputs='Current observation, candidate normalized action, and optional recorded history only',
                excluded=dict(multi_plan_window_count=len(labels['window_rows']),
                              source=str(SOURCE / 'LABELS.json'),
                              reason='More than one plan changes budget; not single-candidate quality labels'),
                caveats=['Outcome-selected development scenes and early-stopped rescue searches; not independent test data',
                         'Replay-matched canonical scene, observations, action history and budget history; no full simulator-state serialization',
                         'One observed branch per candidate; labels are outcomes, not calibrated success probabilities',
                         'Nine states include a shared past165 plan: handover/3 p1 and eight hanging_mug/9 window-second states; valid conditional data, not pure97 trunks',
                         'All candidate actions are normalized model outputs; task outcomes follow policy denormalization and first8 execution',
                         'Grouped evaluation must keep both candidates and all states from a scene together'])


def report(data):
    s = data['summary']
    lines = ['# 候选动作质量数据审计', '',
             '本文件由 build_dataset.py 生成；仅检查已有记录，没有新GPU推理或模拟器分叉。', '',
             f"纳入 {s['states']} 个同状态候选对、{s['scene_groups']} 个场景组、{s['tasks']} 个任务。每对有97/165两个完整候选动作，共84个有后续结果的候选。",
             '', '|结局|状态对数|', '|---|---:|']
    for label in ('rescue', 'harm', 'both_succeed', 'both_fail'):
        lines.append(f"|{label}|{s['outcome_counts'].get(label, 0)}|")
    lines += ['', f"有历史状态{s['history_states']}个，结局：{json.dumps(s['history_outcome_counts'], ensure_ascii=False)}。",
              f"另有{s['excluded_multi_plan_windows']}个多plan干预窗口，全部排除出本轮单候选质量监督。", '',
              '监督含义：执行当前候选的前8个动作，之后使用固定97策略直至成功或相同剩余环境步数上限；两候选当前为97/165。独立检查了两边实际后续预算全部为97，并检查名义计划没有在成功提前结束之后隐藏未来升级。', '',
              '同起点证据：canonical pair及seed一致；两轨迹在干预前的全部输入hash、动作hash、预算和mask一致；当前NPZ的图像、本体状态、prompt和seed逐元素一致；配置、模型路径、动作范围与总步数限制一致。当前NPZ与episode中的动作数组、action hash完全一致。源episode、输入、规则、runtime及warmup文件均固定hash。', '',
              '证据边界：旧实验通过相同场景和动作前缀重放到分叉点，没有保存完整SAPIEN内部状态快照，因此不能宣称逐隐藏物理变量的快照恢复已被验证。', '',
              '共有9个状态的共同前缀含一次165：handover_block/3 的p1正例，以及hanging_mug/9的8个窗口第二plan（均都失败）。例如handover两边共同的p0使用165；这些是合法的条件状态，后续全部97，但并非纯97轨迹的相应plan。CASES中prefix_has_high和prefix_budget_sequence明确标记；不得与原纯97轨迹同索引观测混合。', '',
              '候选action是model.infer_action的归一化输出（float32存储、32×14），不是机器人物理坐标。deploy_policy随后反归一化并执行前8动作；不能把它与proprio直接相减当物理误差。', '',
              '这些是已看过结果的开发数据，存在按历史差异选场景与首次救回后停止搜索的选择偏差。模型评估必须按scene分组，成对候选不可分开，不能称为新场景独立SR验证。每候选仅一次观测结局，不能直接当作准确成功概率。', '',
              'CASES.json保留原始low_success/high_success、current兼容描述、候选来源、动作、前缀摘要与所有来源hash。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = build()
    target = ROOT / 'CASES.json'
    rendered = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    notes = report(data)
    if args.check:
        assert target.read_text() == rendered
        assert (ROOT / 'DATA_AUDIT_ZH.md').read_text() == notes
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered)
        (ROOT / 'DATA_AUDIT_ZH.md').write_text(notes)
    print(json.dumps(data['summary'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
