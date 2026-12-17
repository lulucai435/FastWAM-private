"""Matched-scene comparison of six fixed-plan4 controls and frozen stage results."""
from common import ROOT, PARENT, cases, protocol, read, write, sha, episode_path, pair_path


def planned_budget(index):
    return 165 if index == 3 else 97


def compare_to_acquire(acquire, fixed):
    """Same observed schedule is not evidence of a better state-based choice."""
    expected_same = all(p['budget'] == planned_budget(i) for i, p in enumerate(acquire['plans']))
    result = dict(expected_same_budget_policy=expected_same,
                  original_acquire_trigger_plan_index0=acquire['trigger_plan'],
                  original_acquire_success=acquire['success'], fixed4_completed=fixed is not None)
    if fixed is None:
        return result
    assert fixed['pair_sha256'] == acquire['pair_sha256']
    assert fixed['scene_seed'] == acquire['scene_seed']
    assert all(p['budget'] == planned_budget(i) for i, p in enumerate(fixed['plans']))
    keys = ('input_sha256', 'action_sha256', 'stage_observation_sha256')
    equal_length = len(fixed['plans']) == len(acquire['plans'])
    content_exact = equal_length and all(
        all(a[k] == b[k] for k in keys) for a, b in zip(acquire['plans'], fixed['plans']))
    endpoint_exact = all(acquire[k] == fixed[k] for k in ('success', 'steps', 'replans'))
    result.update(
        fixed4_success=fixed['success'],
        fixed4_trigger_plan_index0=fixed['trigger_plan'],
        same_success=fixed['success'] == acquire['success'],
        realized_budget_sequence_equal=equal_length and
            [p['budget'] for p in fixed['plans']] == [p['budget'] for p in acquire['plans']],
        full_input_action_stage_trace_exact=content_exact,
        endpoint_exact=endpoint_exact,
        expected_equal_replay_confirmed=(content_exact and endpoint_exact) if expected_same else None)
    return result


def summarize(rows, controls=None):
    n = len(rows)
    plans = sum(r['replans'] for r in rows)
    out = dict(completed=n, expected=6, successes=sum(r['success'] for r in rows),
               success_rate=sum(r['success'] for r in rows)/n if n else None,
               triggered=sum(r['triggered'] for r in rows), total_plans=plans,
               total_layer_calls=sum(r['total_layer_calls'] for r in rows),
               mean_layer_calls_per_plan=sum(r['total_layer_calls'] for r in rows)/plans if plans else None,
               total_selection_and_model_ms=sum(r['total_selection_and_model_ms'] for r in rows),
               total_selector_ms=sum(r['total_selector_ms'] for r in rows),
               trigger_plans_index0=[r['trigger_plan'] for r in rows])
    if controls is not None:
        assert len(controls) == len(rows)
        assert all((a['task'],a['canonical_scene_id'],a['pair_sha256']) ==
                   (b['task'],b['canonical_scene_id'],b['pair_sha256']) for a,b in zip(controls,rows))
        out.update(paired_rescues=sum(not a['success'] and b['success'] for a,b in zip(controls,rows)),
                   paired_harms=sum(a['success'] and not b['success'] for a,b in zip(controls,rows)))
    return out


def brief(row):
    return {key: row[key] for key in (
        'scene_seed','success','steps','replans','triggered','trigger_plan',
        'total_layer_calls','total_selector_ms','total_selection_and_model_ms',
        'rollout_wall_s','warmup_ms','video_path')}


def analyze():
    source_manifest = sha(PARENT/'MANIFEST.json')
    current_manifest = sha(ROOT/'MANIFEST.json') if (ROOT/'MANIFEST.json').exists() else None
    source_files = {str(PARENT/'MANIFEST.json'):source_manifest}
    originals, new_rows, matched_controls, scenes = [], [], [], []
    for task in protocol()['tasks']:
        for spec in cases(task):
            scene = spec['scene_id']
            assert spec['arm'] == 'fixed_plan4_once'
            originals_for_scene = {}
            for arm, index in [('fixed97',spec['control_index']),
                               ('acquire_once',spec['source_acquire_index'])]:
                source_path = PARENT/'runs'/task/'search/episodes'/f'{index:04d}.json'
                row = read(source_path)
                source_files[str(source_path)] = sha(source_path)
                source = spec['source_control' if arm == 'fixed97' else 'source_acquire']
                assert str(source_path) == source['path']
                assert source_files[str(source_path)] == source['sha256']
                assert row['manifest_sha256'] == source_manifest
                assert (row['task'],row['canonical_scene_id'],row['case']['arm']) == (task,scene,arm)
                assert row['pair_sha256'] == sha(pair_path(task,spec['case_id']))
                originals_for_scene[arm] = row
                originals.append(row)
            current_path = episode_path(task,'search',spec['case_id'])
            new = read(current_path) if current_path.exists() else None
            if new is not None:
                assert new['manifest_sha256'] == current_manifest and new['case'] == spec
                assert new['pair_sha256'] == originals_for_scene['fixed97']['pair_sha256']
                assert new['scene_seed'] == originals_for_scene['fixed97']['scene_seed']
                new_rows.append(new)
                matched_controls.append(originals_for_scene['fixed97'])
            comparison = compare_to_acquire(originals_for_scene['acquire_once'],new)
            scenes.append(dict(task=task,scene_id=scene,arms={
                **{arm:brief(row) for arm,row in originals_for_scene.items()},
                'fixed_plan4_once':brief(new) if new is not None else None},
                comparison=comparison))
    old97 = [r for r in originals if r['case']['arm']=='fixed97']
    oldacq = [r for r in originals if r['case']['arm']=='acquire_once']
    assert len(old97)==len(oldacq)==6
    arms = {'fixed97':summarize(old97), 'acquire_once':summarize(oldacq,old97),
            'fixed_plan4_once':summarize(new_rows,matched_controls)}
    completed_same = [s['comparison'] for s in scenes if s['comparison']['expected_same_budget_policy']
                      and s['comparison']['fixed4_completed']]
    result = dict(status='complete' if len(new_rows)==6 else 'running_or_prepared',
        completed_rollouts=len(new_rows),pending_cases=6-len(new_rows),expected_rollouts=6,
        source_rollouts=12,manifest_sha256=current_manifest,source_manifest_sha256=source_manifest,
        arms=arms,scenes=scenes,source_files=source_files,
        identifiability=dict(expected_same_budget_policy_scenes=sum(s['comparison']['expected_same_budget_policy'] for s in scenes),
            expected_different_budget_policy_scenes=sum(not s['comparison']['expected_same_budget_policy'] for s in scenes),
            completed_same_policy_scenes=len(completed_same),
            exact_same_policy_replays=sum(c['expected_equal_replay_confirmed'] for c in completed_same)),
        limits=['Same six development scenes after observing the stage pilot; not new independent validation.',
                'Five original acquire traces already upgrade at index3; their replay cannot identify state-selection advantage.',
                'Only handover scene2 has a different original upgrade position (index2 versus fixed index3).',
                'Old and new runtimes can use different physical H100s; timings are descriptive, not a global speedup claim.',
                'Current fixed-position controller does not use simulator state to choose its budget.'])
    write(ROOT/'results/RESULTS.json',result)
    lines=['# 固定第4次 plan 升级：对照结果','',
           f"新增对照完成 **{len(new_rows)}/6**；原固定97与接近组各6条已经完成。全部使用同一批规范场景。",'',
           '新增规则只在 planning_index=3（第4次plan）用165，其余97；没有新的场景准入、结果筛选或升级窗口搜索。','',
           '| 方法 | 完成 | 成功 | 升级次数合计 | 对固定97救回 | 对固定97伤害 | 总动作blocks | 每plan平均blocks |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v): return '-' if v is None else f'{v:.3f}'
    for arm,s in arms.items():
        lines.append(f"| {arm} | {s['completed']}/6 | {s['successes']} | {s['triggered']} | "
                     f"{s.get('paired_rescues','-')} | {s.get('paired_harms','-')} | {s['total_layer_calls']} | {fmt(s['mean_layer_calls_per_plan'])} |")
    lines+=['','未完成时不要比较不同分母的成功率或总计算量；新对照的救回/伤害只与其已完成场景对应的旧固定97比较。','',
            '## 这项对照能区分什么','',
            '旧接近组的6条轨迹中有5条已在第4次plan升级，因此它们与固定位置方案具有相同预算规则路径。'
            '其中包含挂杯scene1的唯一救回：如果完整复现，这个救回也能由固定早期升级得到。',
            '唯一原升级位置不同的场景是 handover_block/scene2：旧接近组在第3次plan升级，新对照在第4次。'
            '即使这一例结果不同，独立证据也只有一个场景，不能据此声称阶段选择普遍优于固定位置。','',
            f"同预算路径已完成 {len(completed_same)}/5；完整输入/动作/阶段状态轨迹及终点全部精确复现 "
            f"{sum(c['expected_equal_replay_confirmed'] for c in completed_same)}/{len(completed_same)}。",'',
            '| 任务 | scene | 方法 | 成功 | plan数 | 升级plan（从1起） | 总blocks | 选择器+模型秒 |',
            '|---|---:|---|---|---:|---:|---:|---:|']
    for scene in scenes:
        for arm,row in scene['arms'].items():
            if row is None:continue
            trigger='未触发' if row['trigger_plan'] is None else str(row['trigger_plan']+1)
            lines.append(f"| {scene['task']} | {scene['scene_id']} | {arm} | {row['success']} | "
                         f"{row['replans']} | {trigger} | {row['total_layer_calls']} | {row['total_selection_and_model_ms']/1000:.3f} |")
    lines+=['','时延仅作辅助记录：旧、新实验可能使用不同物理GPU；rollout wall还包含首次warmup、模拟器与诊断I/O。'
            '固定位置组保留状态观察用于诊断和共同前缀校验，但观察值不参与预算选择。'
            '不能把含诊断观察的耗时当作固定位置控制器本身的最低成本，也不能据此声称全局加速。','']
    (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines))
    return result


if __name__=='__main__':
    result=analyze()
    print(result['completed_rollouts'],'/',result['expected_rollouts'])
