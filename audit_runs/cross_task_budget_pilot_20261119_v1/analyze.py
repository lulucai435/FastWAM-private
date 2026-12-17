"""Incremental, scene-paired fixed-budget analysis for the new-task pilot."""
from collections import defaultdict

from common import ROOT, cases, protocol, write, sha, load_episode
from event_summary import summarize_events


ARMS = ('fixed97', 'fixed165')
BUDGETS = {'fixed97': 97, 'fixed165': 165}


def scene_key(row):
    return row['task'], int(row['canonical_scene_id'])


def actual_calls(row):
    plans = row['plans']
    budget = BUDGETS[row['case']['arm']]
    assert row['replans'] == len(plans) > 0
    for index, plan in enumerate(plans):
        assert plan['planning_index'] == index
        assert plan['budget'] == plan['layer_calls'] == budget
        assert plan['shadow_extra_layer_calls'] == 0
    calls = sum(plan['layer_calls'] for plan in plans)
    assert calls == row['total_layer_calls']
    return calls


def timing_summary(rows):
    """Keep timing coverage explicit; an absent measurement is not zero."""
    aliases = {
        'selection_and_model_ms': ('total_selection_and_model_ms',),
        'planning_ms': ('total_planning_ms',),
        'selector_ms': ('total_selector_ms',),
        'observer_ms': ('total_observer_ms',),
        'controller_ms': ('total_controller_ms',),
        'diagnostic_io_ms': ('diagnostic_io_ms',),
        'rollout_wall_s': ('rollout_wall_s',),
        'warmup_ms': ('warmup_ms',),
    }
    result = {}
    for name, keys in aliases.items():
        values = [row[key] for row in rows for key in keys
                  if key in row and row[key] is not None]
        result[name] = dict(measured_rollouts=len(values),
                            total=sum(values) if values else None,
                            mean=sum(values) / len(values) if values else None)
    return result


def summarize(rows, expected=None):
    assert len({scene_key(row) for row in rows}) == len(rows)
    n = len(rows)
    plans = sum(row['replans'] for row in rows)
    calls = sum(actual_calls(row) for row in rows)
    successes = sum(bool(row['success']) for row in rows)
    return dict(completed=n, expected=n if expected is None else expected,
                successes=successes, success_rate=successes / n if n else None,
                total_plans=plans, total_actual_layer_calls=calls,
                mean_actual_layer_calls_per_plan=calls / plans if plans else None,
                mean_rollout_plans=plans / n if n else None,
                mean_rollout_total_actual_layer_calls=calls / n if n else None)


def assert_paired(reference, intervention):
    assert scene_key(reference) == scene_key(intervention)
    assert reference['pair_sha256'] == intervention['pair_sha256'], 'Canonical pair differs'
    assert reference['scene_seed'] == intervention['scene_seed'], 'Scene seed differs'
    assert reference['case']['arm'] == 'fixed97'
    assert intervention['case']['arm'] == 'fixed165'


def paired_summary(reference_rows, intervention_rows):
    """Join by immutable scene identity, including only complete pairs."""
    reference = {scene_key(row): row for row in reference_rows}
    intervention = {scene_key(row): row for row in intervention_rows}
    assert len(reference) == len(reference_rows) and len(intervention) == len(intervention_rows)
    keys = sorted(reference.keys() & intervention.keys())
    pairs = [(reference[key], intervention[key]) for key in keys]
    for left, right in pairs:
        assert_paired(left, right)
    n = len(pairs)
    rescues = sum(not a['success'] and b['success'] for a, b in pairs)
    harms = sum(a['success'] and not b['success'] for a, b in pairs)
    return dict(paired_scenes=n, scene_keys=[list(key) for key in keys],
                reference=summarize([a for a, _ in pairs]),
                intervention=summarize([b for _, b in pairs]),
                rescues=rescues, harms=harms,
                both_success=sum(a['success'] and b['success'] for a, b in pairs),
                both_failure=sum(not a['success'] and not b['success'] for a, b in pairs),
                paired_success_rate_difference=(rescues - harms) / n if n else None,
                mean_paired_rollout_actual_calls_difference=(
                    sum(actual_calls(b) - actual_calls(a) for a, b in pairs) / n if n else None),
                mean_paired_plan_count_difference=(
                    sum(b['replans'] - a['replans'] for a, b in pairs) / n if n else None))


def scene_specs(config, case_map):
    assert tuple(config['arms']) == ARMS
    assert set(case_map) == set(config['tasks'])
    result = {}
    for task in config['tasks']:
        declared = case_map[task]
        assert len(declared) == config['scenes_per_task'] * len(ARMS)
        grouped = defaultdict(dict)
        for index, spec in enumerate(declared):
            scene, arm = int(spec['scene_id']), spec['arm']
            assert spec['case_id'] == index
            assert scene == index // len(ARMS)
            assert arm == ARMS[index % len(ARMS)]
            assert spec['control_index'] == scene * len(ARMS)
            assert arm not in grouped[scene]
            grouped[scene][arm] = spec
        for scene, specs in grouped.items():
            assert set(specs) == set(ARMS)
            result[task, scene] = specs
    return result


def brief(row):
    keys = ('scene_seed', 'success', 'steps', 'replans', 'total_layer_calls', 'video_path')
    result = {key: row[key] for key in keys if key in row}
    result['physical_event_summary'] = summarize_events(row)
    return result


def build_result(config, case_map, episodes, manifest=None):
    specs = scene_specs(config, case_map)
    expected = sum(len(value) for value in case_map.values())
    assert expected == config['maximum_rollouts']
    lookup = {(row['task'], int(row['canonical_scene_id']), row['case']['arm']): row for row in episodes}
    assert len(lookup) == len(episodes), 'Duplicate scene/arm result'
    for (task, scene, arm), row in lookup.items():
        assert (task, scene) in specs and row['case'] == specs[task, scene][arm]
        assert row['episode_id'] == row['case']['case_id']
        actual_calls(row)
    complete_keys = [key for key in sorted(specs) if all((*key, arm) in lookup for arm in ARMS)]
    matched = {arm: [lookup[(*key, arm)] for key in complete_keys] for arm in ARMS}
    comparison = paired_summary(matched['fixed97'], matched['fixed165'])
    progress = {arm: dict(completed=sum(r['case']['arm'] == arm for r in episodes),
                         expected=len(specs)) for arm in ARMS}
    subgroups = {}
    for task in config['tasks']:
        selected = {arm: [r for r in matched[arm] if r['task'] == task] for arm in ARMS}
        subgroups[task] = dict(expected_scenes=config['scenes_per_task'],
                              complete_scenes=len(selected['fixed97']),
                              paired=paired_summary(selected['fixed97'], selected['fixed165']))
    scenes = [dict(task=task, scene_id=scene, complete=(task, scene) in complete_keys,
                   arms={arm: brief(lookup[task, scene, arm]) if (task, scene, arm) in lookup else None
                         for arm in ARMS}) for task, scene in specs]
    completion = 'complete' if len(episodes) == expected else 'running_or_prepared'
    return dict(status=completion, manifest_sha256=manifest,
                completed_rollouts=len(episodes), expected_rollouts=expected,
                pending_cases=expected - len(episodes), expected_scenes=len(specs),
                complete_scenes=len(complete_keys), pending_scenes=len(specs) - len(complete_keys),
                independent_unit='canonical_scene; two budgets are repeated measurements of one scene',
                progress_by_arm=progress,
                primary_complete_scene_comparison=dict(
                    scene_keys=[list(key) for key in complete_keys],
                    arms={arm: summarize(matched[arm], len(specs)) for arm in ARMS},
                    paired={'fixed165_vs_fixed97': comparison}),
                timing_diagnostics=dict(
                    scope='Complete pairs only; diagnostic I/O and fixed branch order confound timing.',
                    paired_scenes=len(complete_keys),
                    arms={arm: timing_summary(matched[arm]) for arm in ARMS}),
                declared_task_subgroups=subgroups, scenes=scenes,
                limits=[
                    'A small new-task pilot outside the previous 12-task static ACS cohort, not an unbiased task benchmark.',
                    'Native expert/reconstruction admission is retained; policy outcomes never select or replace scenes.',
                    'Only complete scene pairs enter success-rate and compute comparisons; unfinished arms only contribute progress.',
                    'fixed165 uses 165 on every scored plan, including the first; fixed97 uses 97 throughout.',
                    'Scored calls exclude warmup and are measured, not inferred solely from arm names.',
                    'Higher per-plan budget can change rollout length, so total rollout calls are reported separately.',
                    'Simulator observations are privileged diagnostic data; this study does not deploy a stage selector.',
                    'Native success predicates have task-specific limitations recorded in TASKS_ZH.md.',
                    'Fixed branch order, warmup and diagnostic I/O prevent timing from establishing deployment acceleration.',
                    'Asset availability and prior task coverage do not establish checkpoint task mastery or ACS generalization.'])


def render_report(result):
    primary = result['primary_complete_scene_comparison']
    comparison = primary['paired']['fixed165_vs_fixed97']
    def fmt(value, digits=2):
        return '—' if value is None else f'{value:.{digits}f}'
    def pct(value):
        return '—' if value is None else f'{100 * value:.1f}%'
    lines = ['# 四个新增任务的固定预算配对试验', '',
        f"已完成 **{result['completed_rollouts']}/{result['expected_rollouts']}** 条 rollout；"
        f"两分支均完成的配对场景 **{result['complete_scenes']}/{result['expected_scenes']}**。", '',
        '每个场景先运行 fixed97，再运行全程 fixed165。场景只经原生专家与重建准入；'
        '失败保留，不依据模型成功率更换场景。当前阶段检验固定预算迁移并记录全程物理状态。', '',
        '## 完整场景配对结果', '',
        '以下 SR 和计算量使用相同的完整配对场景；独立单位是 scene。未完成配对不进入比较。', '',
        '| 分支 | 完整场景 | 成功 / SR | plans 总数 | 实测 calls/plan | 实测 calls 总计 | 平均 rollout 总 calls |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm, row in primary['arms'].items():
        lines.append(f"| {arm} | {row['completed']} | {row['successes']}/{row['completed']} / "
                     f"{pct(row['success_rate'])} | {row['total_plans']} | "
                     f"{fmt(row['mean_actual_layer_calls_per_plan'])} | {row['total_actual_layer_calls']} | "
                     f"{fmt(row['mean_rollout_total_actual_layer_calls'])} |")
    lines += ['', f"fixed165 相对 fixed97：救回 {comparison['rescues']}，伤害 {comparison['harms']}，"
              f"双成功 {comparison['both_success']}，双失败 {comparison['both_failure']}；"
              f"配对 SR 差 {pct(comparison['paired_success_rate_difference'])}。", '',
              '每 plan 固定 calls 不等于 rollout 总计算量固定；提前成功或步数耗尽会改变 plans 数。', '',
              '## 预定任务分层', '',
              '| 任务 | 完整 scene / 预定 | fixed97 SR | fixed165 SR | 救回 | 伤害 |',
              '|---|---:|---:|---:|---:|---:|']
    for task, row in result['declared_task_subgroups'].items():
        pair = row['paired']
        lines.append(f"| {task} | {row['complete_scenes']}/{row['expected_scenes']} | "
                     f"{pct(pair['reference']['success_rate'])} | {pct(pair['intervention']['success_rate'])} | "
                     f"{pair['rescues']} | {pair['harms']} |")
    lines += ['', '## 运行进度与时间诊断', '',
              '；'.join(f"{arm} 已完成 {row['completed']}/{row['expected']}"
                       for arm, row in result['progress_by_arm'].items()) + '。', '',
              '时间数据在 RESULTS.json 的 timing_diagnostics 中按完整配对单独统计，'
              '每项保留实际测量条数，缺值不作零。warmup、模型规划、selector、rollout wall 分开；'
              '固定分支顺序及诊断 I/O 会影响时延，这些记录不直接支持部署加速结论。', '',
              '任务对象与原生成功条件见 TASKS_ZH.md。全程物理状态仅用于后续信号探索；'
              '本次不移植旧任务的首次接近阈值，也不将专家阶段当作模型的实际技能标签。', '',
              '## 已完成轨迹的物理事件（plan 从 1 起）', '',
              '下表描述所有已完成分支的观测，不要求配对完整，也不进入上方 SR 分母。'
              '只在 plan 前采样，可能漏掉短接触和最后一次规划之后的事件；未知接触不会作无接触。'
              '高度是物体原点相对初始高度，不能单独证明离桌。', '',
              '| 任务 / scene | 分支 | 对象 | 首次夹爪接触 | 首次接触退出 | 高度增量≥2cm | 关节位移≥.05rad | 接触未知采样数 |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    def event_index(value):
        return '未观测' if value is None else str(value)
    for scene in result['scenes']:
        for arm, row in scene['arms'].items():
            if row is None:
                continue
            for name, event in row['physical_event_summary']['objects'].items():
                joint = event['joint_displacement']
                joint_index = event_index(joint['first_at_least_0p05rad_plan1']) if joint['status'] == 'applicable' else '不适用'
                lines.append(f"| {scene['task']} / {scene['scene_id']} | {arm} | {name} | "
                             f"{event_index(event['first_observed_gripper_contact_plan1']['any'])} | "
                             f"{event_index(event['first_observed_gripper_contact_exit_plan1']['any'])} | "
                             f"{event_index(event['first_height_above_initial_0p02m_plan1'])} | {joint_index} | "
                             f"{event['contact_sample_counts']['any']['unknown']} |")
    lines.append('')
    return '\n'.join(lines)


def analyze():
    config = protocol()
    case_map = {task: cases(task) for task in config['tasks']}
    manifest = sha(ROOT / 'MANIFEST.json') if (ROOT / 'MANIFEST.json').exists() else None
    episodes = []
    for task, task_cases in case_map.items():
        for spec in task_cases:
            row = load_episode(task, 'search', spec['case_id'])
            if row is not None:
                assert row['case'] == spec
                assert row['manifest_sha256'] == manifest
                episodes.append(row)
    result = build_result(config, case_map, episodes, manifest)
    write(ROOT / 'results/RESULTS.json', result)
    (ROOT / 'results/REPORT_ZH.md').write_text(render_report(result))
    return result


if __name__ == '__main__':
    result = analyze()
    print(result['completed_rollouts'], '/', result['expected_rollouts'])
