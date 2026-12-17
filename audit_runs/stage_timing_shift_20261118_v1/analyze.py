"""Scene-paired, incremental analysis of the prospective position-shift test."""
from collections import Counter, defaultdict

from common import ROOT, cases, protocol, read, write, sha, episode_path, pair_path


def scene_key(row):
    return row['task'], int(row['canonical_scene_id'])


def actual_calls(row):
    """Count measured scored calls, separately from requested budget labels."""
    plans = row['plans']
    assert row['replans'] == len(plans) > 0
    for index, plan in enumerate(plans):
        assert plan['planning_index'] == index
        assert plan['layer_calls'] == plan['budget']
        assert plan['shadow_extra_layer_calls'] == 0
    calls = sum(plan['layer_calls'] for plan in plans)
    assert calls == row['total_layer_calls']
    return calls


def summarize(rows, expected=None):
    """One arm's descriptive totals; each row here is a distinct scene."""
    assert len({scene_key(row) for row in rows}) == len(rows)
    n = len(rows)
    plans = sum(row['replans'] for row in rows)
    calls = sum(actual_calls(row) for row in rows)
    triggers = Counter('untriggered' if row['trigger_plan'] is None else str(row['trigger_plan'])
                       for row in rows)
    phases, rules = Counter(), Counter()
    for row in rows:
        trigger = row['trigger_plan']
        high = [i for i, plan in enumerate(row['plans']) if plan['budget'] == 165]
        assert len(high) <= 1
        assert trigger == (high[0] if high else None)
        assert bool(row['triggered']) == bool(high)
        if trigger is not None:
            decision = row['plans'][trigger]['decision']
            phase = 'fixed_position' if row['case']['arm'] == 'fixed_plan4_once' else decision['phase']
            phases[phase] += 1
            rules[decision['rule']] += 1
    return dict(completed=n, expected=expected if expected is not None else n,
                successes=sum(bool(row['success']) for row in rows),
                success_rate=sum(bool(row['success']) for row in rows) / n if n else None,
                triggered=sum(bool(row['triggered']) for row in rows),
                untriggered=sum(not row['triggered'] for row in rows),
                trigger_plans_index0=dict(sorted(triggers.items())),
                trigger_phases=dict(sorted(phases.items())), trigger_rules=dict(sorted(rules.items())),
                total_plans=plans, total_actual_layer_calls=calls,
                total_incremental_calls_over97_at_same_rollout_length=calls - plans * 97,
                mean_actual_layer_calls_per_plan=calls / plans if plans else None,
                mean_rollout_total_actual_layer_calls=calls / n if n else None,
                total_selection_and_model_ms=sum(row['total_selection_and_model_ms'] for row in rows),
                total_selector_ms=sum(row['total_selector_ms'] for row in rows),
                total_rollout_wall_s=sum(row['rollout_wall_s'] for row in rows),
                total_warmup_ms=sum(row['warmup_ms'] for row in rows))


def assert_paired(reference, intervention):
    assert scene_key(reference) == scene_key(intervention), 'Pair must share task and canonical scene'
    assert reference['pair_sha256'] == intervention['pair_sha256'], 'Canonical pair differs'
    assert reference['scene_seed'] == intervention['scene_seed'], 'Scene seed differs'


def paired_summary(reference_rows, intervention_rows):
    """Join by scene, never by arm row order or independent rollout counts."""
    reference = {scene_key(row): row for row in reference_rows}
    intervention = {scene_key(row): row for row in intervention_rows}
    assert len(reference) == len(reference_rows) and len(intervention) == len(intervention_rows)
    keys = sorted(reference.keys() & intervention.keys())
    left, right = [reference[key] for key in keys], [intervention[key] for key in keys]
    for a, b in zip(left, right):
        assert_paired(a, b)
    n = len(keys)
    rescues = sum(not a['success'] and b['success'] for a, b in zip(left, right))
    harms = sum(a['success'] and not b['success'] for a, b in zip(left, right))
    return dict(paired_scenes=n, scene_keys=[list(key) for key in keys],
                reference=summarize(left), intervention=summarize(right),
                rescues=rescues, harms=harms,
                both_success=sum(a['success'] and b['success'] for a, b in zip(left, right)),
                both_failure=sum(not a['success'] and not b['success'] for a, b in zip(left, right)),
                paired_success_rate_difference=(rescues - harms) / n if n else None,
                mean_paired_rollout_actual_calls_difference=(
                    sum(actual_calls(b) - actual_calls(a) for a, b in zip(left, right)) / n if n else None))


def compare_schedules(acquire, fixed, fixed_plan_index0):
    """Observed budget-path distinction, without imputing unobserved triggers."""
    trigger = acquire['trigger_plan']
    same_observed_schedule = all(
        p['budget'] == (165 if i == fixed_plan_index0 else 97)
        for i, p in enumerate(acquire['plans']))
    result = dict(acquire_trigger_plan_index0=trigger, fixed_plan_index0=fixed_plan_index0,
                  acquire_untriggered=trigger is None,
                  different_trigger_position=trigger is not None and trigger != fixed_plan_index0,
                  differs_from_fixed_schedule_on_acquire_path=not same_observed_schedule,
                  untriggered_before_fixed_position=(trigger is None and len(acquire['plans']) <= fixed_plan_index0),
                  fixed_completed=fixed is not None)
    if fixed is None:
        return result
    assert_paired(acquire, fixed)
    assert all(p['budget'] == (165 if i == fixed_plan_index0 else 97)
               for i, p in enumerate(fixed['plans']))
    a, b = acquire['plans'], fixed['plans']
    same_length = len(a) == len(b)
    trace_keys = ('input_sha256', 'action_sha256', 'stage_observation_sha256')
    exact = same_length and all(all(x[key] == y[key] for key in trace_keys) for x, y in zip(a, b))
    endpoint = all(acquire[key] == fixed[key] for key in ('success', 'steps', 'replans'))
    result.update(realized_budget_sequence_equal=same_length and
                  [p['budget'] for p in a] == [p['budget'] for p in b],
                  full_input_action_stage_trace_exact=exact, endpoint_exact=endpoint,
                  same_observed_schedule_replay_confirmed=(exact and endpoint) if same_observed_schedule else None)
    return result


def scene_specs(case_map, arms):
    """All denominators derive from declared cases, including unfinished scenes."""
    result = {}
    for task, task_cases in case_map.items():
        grouped = defaultdict(dict)
        for spec in task_cases:
            arm, scene = spec['arm'], int(spec['scene_id'])
            assert arm in arms and arm not in grouped[scene]
            grouped[scene][arm] = spec
        for scene, specs in grouped.items():
            assert set(specs) == set(arms), 'Every declared scene must have every arm'
            result[task, scene] = specs
    return result


def scene_stratum(spec):
    """Retain the declared stratum without inferring it from observed outcomes."""
    for key in ('perturbation_group', 'distance_group', 'stratum', 'bucket'):
        if key in spec:
            return str(spec[key])
    perturbation = spec.get('perturbation', {})
    if isinstance(perturbation, dict):
        for key in ('band', 'group', 'bucket', 'stratum', 'name'):
            if key in perturbation:
                return str(perturbation[key])
    return 'unspecified'


def brief(row):
    return {key: row[key] for key in (
        'scene_seed', 'success', 'steps', 'replans', 'triggered', 'trigger_plan',
        'total_layer_calls', 'total_selector_ms', 'total_selection_and_model_ms',
        'rollout_wall_s', 'warmup_ms', 'video_path')}


def build_result(config, case_map, episodes, manifest=None):
    arms = config['arms']
    specs = scene_specs(case_map, arms)
    expected = sum(len(value) for value in case_map.values())
    assert expected == config['maximum_rollouts']
    fixed_index = int(config['fixed_plan_index0'])
    lookup = {(row['task'], int(row['canonical_scene_id']), row['case']['arm']): row for row in episodes}
    assert len(lookup) == len(episodes)
    for (task, scene, arm), row in lookup.items():
        assert (task, scene) in specs and row['case'] == specs[task, scene][arm]
        actual_calls(row)
    complete_keys = [key for key in sorted(specs) if all((*key, arm) in lookup for arm in arms)]
    rows = {arm: [r for r in episodes if r['case']['arm'] == arm] for arm in arms}
    matched = {arm: [lookup[(*key, arm)] for key in complete_keys] for arm in arms}
    for key in complete_keys:
        for arm in arms[1:]:
            assert_paired(lookup[(*key, arms[0])], lookup[(*key, arm)])
    pair_names = [('fixed97', 'acquire_once'), ('fixed97', 'fixed_plan4_once'),
                  ('fixed_plan4_once', 'acquire_once')]
    def comparisons(selected):
        return {f'{b}_vs_{a}': paired_summary(selected[a], selected[b]) for a, b in pair_names}
    scenes, schedule_comparisons = [], []
    for key in sorted(specs):
        task, scene = key
        group = scene_stratum(specs[key]['fixed97'])
        scene_rows = {arm: lookup.get((*key, arm)) for arm in arms}
        comparison = (compare_schedules(scene_rows['acquire_once'], scene_rows['fixed_plan4_once'], fixed_index)
                      if scene_rows['acquire_once'] is not None else None)
        entry = dict(task=task, scene_id=scene, perturbation_group=group,
                     complete=key in complete_keys,
                     arms={arm: brief(row) if row is not None else None for arm, row in scene_rows.items()},
                     schedule_comparison=comparison)
        scenes.append(entry)
        if comparison is not None:
            schedule_comparisons.append((key, comparison))
    different_keys = [key for key, value in schedule_comparisons if key in complete_keys
                      and value['differs_from_fixed_schedule_on_acquire_path']]
    different_rows = {arm: [lookup[(*key, arm)] for key in different_keys] for arm in arms}
    timing_keys = [key for key, value in schedule_comparisons if key in complete_keys
                   and value['different_trigger_position']
                   and lookup[(*key, 'fixed_plan4_once')]['triggered']]
    missed_keys = [key for key, value in schedule_comparisons if key in complete_keys
                   and value['acquire_untriggered']]
    def subgroup(keys):
        selected = {arm: [lookup[(*key, arm)] for key in keys] for arm in arms}
        return dict(scene_count=len(keys), scene_keys=[list(key) for key in keys],
                    arms={arm: summarize(selected[arm]) for arm in arms}, paired=comparisons(selected))
    subgroups = {}
    for task, group in sorted({(key[0], scene_stratum(specs[key]['fixed97'])) for key in specs}):
        keys = [key for key in complete_keys if key[0] == task and scene_stratum(specs[key]['fixed97']) == group]
        declared = sum(key[0] == task and scene_stratum(specs[key]['fixed97']) == group for key in specs)
        selected = {arm: [lookup[(*key, arm)] for key in keys] for arm in arms}
        subgroups[f'{task}/{group}'] = dict(expected_scenes=declared, complete_scenes=len(keys),
            arms={arm: summarize(selected[arm], declared) for arm in arms}, paired=comparisons(selected))
    same_completed = [value for key, value in schedule_comparisons if key in complete_keys
                      and not value['differs_from_fixed_schedule_on_acquire_path']]
    integrity_issues = [dict(task=key[0], scene_id=key[1],
                            issue='same_observed_budget_rule_but_input_action_state_or_endpoint_differs')
                        for key, value in schedule_comparisons if value['fixed_completed']
                        and value.get('same_observed_schedule_replay_confirmed') is False]
    completion = 'complete' if len(episodes) == expected else 'running_or_prepared'
    return dict(status='audit_failed' if integrity_issues else completion,
                completion_status=completion, integrity_issues=integrity_issues,
                manifest_sha256=manifest, completed_rollouts=len(episodes), expected_rollouts=expected,
                pending_cases=expected - len(episodes), expected_scenes=len(specs),
                complete_scenes=len(complete_keys), pending_scenes=len(specs) - len(complete_keys),
                independent_unit='canonical_scene; three arms are repeated measurements of one scene',
                fixed_plan_index0=fixed_index,
                arms={arm: summarize(rows[arm], len(specs)) for arm in arms},
                primary_complete_scene_comparison=dict(
                    scene_keys=[list(key) for key in complete_keys],
                    arms={arm: summarize(matched[arm], len(specs)) for arm in arms},
                    paired=comparisons(matched)),
                available_pairwise_comparisons=comparisons(rows),
                trigger_diagnostics=dict(
                    completed_acquire_scenes=len(rows['acquire_once']),
                    trigger_distribution_index0=summarize(rows['acquire_once'])['trigger_plans_index0'],
                    trigger_at_fixed_position_scenes=sum(v['acquire_trigger_plan_index0'] == fixed_index for _, v in schedule_comparisons),
                    different_trigger_position_scenes=sum(v['different_trigger_position'] for _, v in schedule_comparisons),
                    different_observed_schedule_scenes=sum(v['differs_from_fixed_schedule_on_acquire_path'] for _, v in schedule_comparisons),
                    untriggered_scenes=sum(v['acquire_untriggered'] for _, v in schedule_comparisons),
                    untriggered_before_fixed_position_scenes=sum(v['untriggered_before_fixed_position'] for _, v in schedule_comparisons),
                    complete_same_observed_schedule_scenes=len(same_completed),
                    exact_same_observed_schedule_replays=sum(v['same_observed_schedule_replay_confirmed'] for v in same_completed)),
                different_from_plan4_subset=dict(
                    definition='Completed triplets whose acquire budget path differs from the fixed-position rule; includes missed acquire trigger when plan4 is reached.',
                    descriptive_post_rollout_subset=True, independent_validation_set=False,
                    scene_keys=[list(key) for key in different_keys], scene_count=len(different_keys),
                    arms={arm: summarize(different_rows[arm]) for arm in arms}, paired=comparisons(different_rows)),
                equal_one_upgrade_different_timing_subset=dict(**subgroup(timing_keys),
                    definition='Complete triplets: acquire triggered at a different position and fixed-plan4 also triggered; both intervention arms use one +68-call upgrade.',
                    descriptive_post_rollout_subset=True),
                missed_acquire_subset=dict(**subgroup(missed_keys),
                    definition='Complete triplets with no acquire upgrade; do not interpret as equal incremental budget when fixed-plan4 triggers.',
                    descriptive_post_rollout_subset=True),
                declared_subgroups=subgroups, scenes=scenes,
                limits=[
                    'Prospectively declared object-position perturbation stress test, not a representative independent task benchmark.',
                    'Stage selection is a frozen privileged simulator-state rule, not a learned WAM skill or value signal.',
                    'All three arms on a canonical scene are repeated measurements; the independent unit is the scene.',
                    'Primary comparison uses only complete scene triplets; pairwise interim analyses have explicit matched denominators.',
                    'Different-from-plan4 subgroup is identified from observed causal trigger paths; descriptive, not a new confirmatory sample.',
                    'Missed triggers and native step-limit failures are retained; admission cannot inspect policy success.',
                    'Actual scored layer calls exclude warmup; equal upgrade counts need not imply equal rollout total calls.',
                    'The physical GPU changed since the source studies. Source studies supply rules only; cross-study latency comparisons are invalid.',
                    'Timing includes diagnostic overhead and order effects; these results cannot establish actual deployment acceleration.'])


def render_report(result):
    primary = result['primary_complete_scene_comparison']
    def fmt(value, digits=3):
        return '—' if value is None else f'{value:.{digits}f}'
    def percent(value):
        return '—' if value is None else f'{100 * value:.1f}%'
    lines = ['# 初始位置扰动下的阶段触发与固定位置升级对照', '',
        f"已完成 **{result['completed_rollouts']}/{result['expected_rollouts']}** 条 rollout；"
        f"三组均完成的配对场景 **{result['complete_scenes']}/{result['expected_scenes']}**。", '',
        '这是预先声明的近／中／远初始物体位置扰动测试。阶段组使用冻结的 privileged 模拟器状态规则，'
        '不是 WAM 学到的技能阶段或价值信号。场景只经原生专家与重建准入；不根据策略成功率选场景，未触发与失败均保留。', '',
        '## 三组完整配对场景的主比较', '',
        '下表所有分支使用同一批三组均已完成的场景。独立样本单位是 scene，同一 scene 的三条 rollout 不算三个独立样本。', '',
        '| 分支 | 配对场景 | 成功 / SR | 触发 | 实测 calls/plan | 实测 calls 总计 | 平均 rollout 总 calls |',
        '|---|---:|---:|---:|---:|---:|---:|']
    if result['integrity_issues']:
        lines[2:2] = ['**一致性核验失败：相同已观察预算规则路径未精确重放，必须先排查运行或数据问题；'
                      '不能把这些差异解释为控制规则的负结果。**',
                      f"问题场景：`{result['integrity_issues']}`。", '']
    for arm, row in primary['arms'].items():
        lines.append(f"| {arm} | {row['completed']} | {row['successes']} / {percent(row['success_rate'])} | "
                     f"{row['triggered']} | {fmt(row['mean_actual_layer_calls_per_plan'])} | "
                     f"{row['total_actual_layer_calls']} | {fmt(row['mean_rollout_total_actual_layer_calls'])} |")
    lines += ['', '| 对照 → 干预 | 配对场景 | 救回 | 伤害 | SR 差值 | 平均 rollout calls 差值 |',
              '|---|---:|---:|---:|---:|---:|']
    for name, row in primary['paired'].items():
        intervention, reference = name.split('_vs_')
        lines.append(f"| {reference} → {intervention} | {row['paired_scenes']} | {row['rescues']} | "
                     f"{row['harms']} | {percent(row['paired_success_rate_difference'])} | "
                     f"{fmt(row['mean_paired_rollout_actual_calls_difference'])} |")
    lines += ['', '## 阶段触发与不同于固定位置的子集', '',
              f"固定位置升级为第 {result['fixed_plan_index0'] + 1} 次 plan；JSON 中所有 plan 索引从 0 起。", '']
    diagnostics = result['trigger_diagnostics']
    lines += [f"接近组已完成 {diagnostics['completed_acquire_scenes']} 个场景；触发位置分布（0起，untriggered 为未触发）："
              f"`{diagnostics['trigger_distribution_index0']}`。其中触发位置不同于固定位置的场景 "
              f"{diagnostics['different_trigger_position_scenes']} 个，未触发 {diagnostics['untriggered_scenes']} 个。", '',
              '未触发但已执行到固定升级位置，也构成预算路径不同；若在固定位置之前终止，不虚构后续触发位置。', '']
    n = diagnostics['completed_acquire_scenes']
    same_position = diagnostics['trigger_at_fixed_position_scenes']
    lines += [f"接近组在固定升级位置触发：{same_position}/{n}"
              f"（{percent(same_position / n if n else None)}）。", '']
    if n and same_position / n >= 0.75:
        lines += ['当前触发仍高度集中于固定位置，预定位置扰动尚未充分制造触发时间变化；'
                  '因此不能把这些重合场景的成功解释为阶段选择相对固定位置的优势。', '']
    subset = result['different_from_plan4_subset']
    lines += [f"在三组均完成的场景中，接近组已观察预算路径不同于固定位置规则的子集为 **{subset['scene_count']}** 个 scene。"
              '这个子集由 rollout 后观察到的触发路径定义，仅用于描述，不能当作新的独立验证集。', '',
              '| 子集分支 | scene数 | 成功 / SR | 升级次数 | 实测 calls/plan | 平均 rollout 总 calls |',
              '|---|---:|---:|---:|---:|---:|']
    for arm, row in subset['arms'].items():
        lines.append(f"| {arm} | {row['completed']} | {row['successes']} / {percent(row['success_rate'])} | {row['triggered']} | "
                     f"{fmt(row['mean_actual_layer_calls_per_plan'])} | {fmt(row['mean_rollout_total_actual_layer_calls'])} |")
    acq_fixed = subset['paired']['acquire_once_vs_fixed_plan4_once']
    lines += ['', f"该子集内接近组相对固定位置组：救回 {acq_fixed['rescues']}，伤害 {acq_fixed['harms']}。"
              f"已完成且预算规则路径相同的场景 {diagnostics['complete_same_observed_schedule_scenes']} 个；"
              f"完整输入／动作／状态轨迹及终点精确复现 {diagnostics['exact_same_observed_schedule_replays']} 个。", '']
    timing, missed = result['equal_one_upgrade_different_timing_subset'], result['missed_acquire_subset']
    timing_pair = timing['paired']['acquire_once_vs_fixed_plan4_once']
    missed_pair = missed['paired']['acquire_once_vs_fixed_plan4_once']
    lines += [f"严格区分时间位置的子集（接近组触发位置不同，且两干预组都恰好升级一次）：{timing['scene_count']} 个 scene；"
              f"接近组相对固定位置组救回 {timing_pair['rescues']}，伤害 {timing_pair['harms']}。", '',
              f"接近组未触发的完整 scene 共 {missed['scene_count']} 个；该子集固定位置组触发 "
              f"{missed['arms']['fixed_plan4_once']['triggered']} 次，接近组触发 0 次；"
              f"救回 {missed_pair['rescues']}，伤害 {missed_pair['harms']}。"
              '有未触发时不能把差异全部归因于升级时机，也不能称为相同增量预算比较。', '',
              '## 按预定任务与扰动分层', '',
              '| 任务 / 扰动 | 完整 scene / 预定 | fixed97 SR | acquire_once SR | fixed_plan4_once SR | 接近触发分布（0起） |',
              '|---|---:|---:|---:|---:|---|']
    for name, group in result['declared_subgroups'].items():
        values = ' | '.join(percent(group['arms'][arm]['success_rate']) for arm in primary['arms'])
        triggers = group['arms']['acquire_once']['trigger_plans_index0']
        lines.append(f"| {name} | {group['complete_scenes']}/{group['expected_scenes']} | {values} | {triggers} |")
    lines += ['', '## 运行进度与逐场景记录', '',
              '各分支已经完成的数量仅用于进度；完成分母不齐时不比较这些分支的未配对 SR 或累计计算量。'
              'RESULTS.json 另含每对分支都已完成的配对分析及其明确 scene 列表。', '',
              '；'.join(f"{arm}: {row['completed']}/{row['expected']}" for arm, row in result['arms'].items()) + '。', '',
              '| 任务 | scene / 扰动 | 分支 | 成功 | plans | 升级 plan（1起） | rollout 总 calls |',
              '|---|---|---|---|---:|---:|---:|']
    for scene in result['scenes']:
        for arm, row in scene['arms'].items():
            if row is None:
                lines.append(f"| {scene['task']} | {scene['scene_id']} / {scene['perturbation_group']} | {arm} | pending | — | — | — |")
                continue
            trigger = '未触发' if row['trigger_plan'] is None else str(row['trigger_plan'] + 1)
            lines.append(f"| {scene['task']} | {scene['scene_id']} / {scene['perturbation_group']} | {arm} | "
                         f"{row['success']} | {row['replans']} | {trigger} | {row['total_layer_calls']} |")
    lines += ['', '每 plan 的 calls 来自实测 layer_calls，rollout 总 calls 是全部已评分 plan 的累计，'
              '不含 warmup。即使都只升级一次，rollout 长度不同也会改变总计算量。', '',
              '本次物理 GPU 已更换，旧实验仅提供冻结规则，不直接比较新旧时延。'
              'selector+model、warmup 和 rollout wall 分别保留于 JSON；后者包含模拟器与诊断 I/O。'
              '分支顺序固定、诊断和首次 warmup 会影响时延，不能据这些记录推断实际部署加速。'
              '本测试也不足以证明阶段选择普遍优于固定位置升级。', '']
    return '\n'.join(lines)


def analyze():
    config = protocol()
    case_map = {task: cases(task) for task in config['tasks']}
    manifest = sha(ROOT / 'MANIFEST.json') if (ROOT / 'MANIFEST.json').exists() else None
    episodes = []
    for task, task_cases in case_map.items():
        for spec in task_cases:
            path = episode_path(task, 'search', spec['case_id'])
            if path.exists():
                row = read(path)
                assert row['manifest_sha256'] == manifest and row['case'] == spec
                assert row['task'] == task and row['episode_id'] == spec['case_id']
                assert row['pair_sha256'] == sha(pair_path(task, spec['case_id']))
                episodes.append(row)
    result = build_result(config, case_map, episodes, manifest)
    write(ROOT / 'results/RESULTS.json', result)
    (ROOT / 'results/REPORT_ZH.md').write_text(render_report(result))
    if result['integrity_issues']:
        raise RuntimeError(('Same-policy replay audit failed; reports saved; stop further rollouts',
                            result['integrity_issues']))
    return result


if __name__ == '__main__':
    result = analyze()
    print(result['completed_rollouts'], '/', result['expected_rollouts'])
