"""Aggregate one fixed first-plan policy on all 120 frozen source scenes.

Only validated completed rollouts count. Missing outcomes remain missing; source
fixed97 successes are never substituted for untested policy outcomes.
"""
import csv
import io
import os
from pathlib import Path

from common import ROOT, read, write, sha, load_episode, load_reused, load_source


def scene_key(spec):
    return spec['task'] + ':' + spec['pair_sha256']


def _atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _source_flags(spec):
    values = {
        'fixed97': spec['source_fixed97_success'],
        'global50': spec['source_global50_success'],
        'full': spec['source_full_success'],
    }
    assert all(type(value) is bool for value in values.values()), values
    return values


def summarize(spec, record, kind):
    assert kind in ('new', 'reused')
    assert type(record['success']) is bool
    assert record['task'] == spec['task']
    assert record['pair_sha256'] == spec['pair_sha256']
    plans = record['plans']
    assert record['replans'] == len(plans) > 0
    calls = [p['layer_calls'] for p in plans]
    assert calls == [165] + [97] * (len(plans) - 1), calls
    assert [p['budget'] for p in plans] == calls
    assert record['total_layer_calls'] == sum(calls)
    assert abs(record['mean_layer_calls'] - sum(calls) / len(calls)) < 1e-9
    low = load_source(spec)
    high = load_source(spec, 'source_global50')
    for source, expected in ((low, spec['source_fixed97_success']),
                             (high, spec['source_global50_success'])):
        assert source['task'] == spec['task']
        assert source['pair_sha256'] == spec['pair_sha256']
        assert source['success'] is expected
    source = (spec['source_intervention'] if kind == 'reused' else {
        'path': str(ROOT / 'runs' / spec['task'] / 'search' / 'episodes' /
                    f"{spec['case_id']:04d}.json"),
    })
    digest = sha(source['path'])
    if 'sha256' in source:
        assert digest == source['sha256']
    flags = _source_flags(spec)
    return dict(
        scene_key=scene_key(spec), task=spec['task'],
        scene_id=spec['source_canonical_scene_id'],
        cohort_name=spec['cohort_name'], phase=spec['phase'], source_kind=kind,
        source_fixed97_success=flags['fixed97'],
        source_global50_success=flags['global50'], source_full_success=flags['full'],
        success=record['success'], delta_vs_fixed97=int(record['success']) - int(flags['fixed97']),
        steps=record['steps'], plans=len(plans), high_plan_numbers1=[1],
        total_layer_calls=sum(calls), mean_layer_calls=sum(calls) / len(calls),
        incremental_calls_over97_same_length=68,
        total_planning_ms=record.get('total_planning_ms'),
        rollout_wall_s=record.get('rollout_wall_s'),
        video_path=record['video_path'], video_sha256=record['video_sha256'],
        episode_path=source['path'], episode_sha256=digest,
        baseline97_path=spec['source_control']['path'],
        global50_path=spec['source_global50']['path'], pair_sha256=spec['pair_sha256'],
    )


def _paired(rows, field):
    both = sum(r['success'] and r[field] for r in rows)
    policy_only = sum(r['success'] and not r[field] for r in rows)
    baseline_only = sum(not r['success'] and r[field] for r in rows)
    neither = sum(not r['success'] and not r[field] for r in rows)
    n = len(rows)
    return dict(paired_scenes=n, policy_successes=both + policy_only,
                baseline_successes=both + baseline_only, both_success=both,
                policy_only_success=policy_only, baseline_only_success=baseline_only,
                both_failure=neither,
                delta_success_rate=(policy_only - baseline_only) / n if n else None,
                policy_success_rate=(both + policy_only) / n if n else None,
                baseline_success_rate=(both + baseline_only) / n if n else None)


def analyze():
    declared = read(ROOT / 'CASES.json')
    all_scenes = declared['all_scenes']
    all_by_key = {scene_key(s): s for s in all_scenes}
    assert len(all_by_key) == len(all_scenes) == 120
    assert len({(s['task'], s['source_canonical_scene_id']) for s in all_scenes}) == 120
    new_specs = [s for task_specs in declared['tasks'].values() for s in task_specs]
    reused_specs = declared['reused']
    assert len(new_specs) == 112 and len(reused_specs) == 8
    new_keys = {scene_key(s) for s in new_specs}
    reused_keys = {scene_key(s) for s in reused_specs}
    assert len(new_keys) == 112 and len(reused_keys) == 8
    assert not new_keys & reused_keys
    assert new_keys | reused_keys == set(all_by_key)
    assert sum(not s['source_fixed97_success'] for s in all_scenes) == 18
    assert sum(s['source_fixed97_success'] for s in all_scenes) == 102
    assert sum(s['phase'] == 'remaining_failures' for s in new_specs) == 10
    assert sum(s['phase'] == 'success_guards' for s in new_specs) == 102

    rows, pending = [], []
    for task, specs in declared['tasks'].items():
        for spec in specs:
            assert spec['task'] == task
            assert _source_flags(spec) == _source_flags(all_by_key[scene_key(spec)])
            record = load_episode(task, 'search', spec['case_id'])
            if record is None:
                pending.append(dict(scene_key=scene_key(spec), task=task,
                                    case_id=spec['case_id'], scene_id=spec['source_canonical_scene_id'],
                                    phase=spec['phase'], cohort_name=spec['cohort_name']))
                continue
            rows.append(summarize(spec, record, 'new'))
    for spec in reused_specs:
        assert _source_flags(spec) == _source_flags(all_by_key[scene_key(spec)])
        record = load_reused(spec)
        assert record is not None, 'Declared reused intervention is missing'
        rows.append(summarize(spec, record, 'reused'))
    rows.sort(key=lambda r: (r['task'], r['scene_id']))
    by_key = {r['scene_key']: r for r in rows}
    assert len(by_key) == len(rows)
    assert len(rows) + len(pending) == 120
    complete = not pending
    if complete:
        assert len(rows) == 120 and set(by_key) == set(all_by_key)

    failed_rows = [r for r in rows if not r['source_fixed97_success']]
    success_rows = [r for r in rows if r['source_fixed97_success']]
    failed_counts = dict(total=18, completed=len(failed_rows), pending=18 - len(failed_rows),
                         rescued=sum(r['success'] for r in failed_rows),
                         still_failed=sum(not r['success'] for r in failed_rows))
    success_counts = dict(total=102, completed=len(success_rows), pending=102 - len(success_rows),
                          retained=sum(r['success'] for r in success_rows),
                          harmed=sum(not r['success'] for r in success_rows))
    phases = {}
    for phase in ('remaining_failures', 'success_guards'):
        target = [s for s in new_specs if s['phase'] == phase]
        done = [r for r in rows if r['source_kind'] == 'new' and r['phase'] == phase]
        phases[phase] = dict(planned=len(target), completed=len(done), pending=len(target) - len(done),
                             success=sum(r['success'] for r in done),
                             failure=sum(not r['success'] for r in done))
    baseline_all = {
        name: dict(successes=sum(_source_flags(s)[name] for s in all_scenes),
                   scenes=120, success_rate=sum(_source_flags(s)[name] for s in all_scenes) / 120)
        for name in ('fixed97', 'global50', 'full')
    }
    assert {k: v['successes'] for k, v in baseline_all.items()} == {
        'fixed97': 102, 'global50': 108, 'full': 105}
    paired = {name: _paired(rows, field) for name, field in (
        ('fixed97', 'source_fixed97_success'), ('global50', 'source_global50_success'),
        ('full', 'source_full_success'))}
    successes = sum(r['success'] for r in rows)
    total_plans = sum(r['plans'] for r in rows)
    total_calls = sum(r['total_layer_calls'] for r in rows)
    task_rows = []
    for task in sorted(declared['tasks']):
        ss = [s for s in all_scenes if s['task'] == task]
        rr = [r for r in rows if r['task'] == task]
        assert len(ss) == 10
        task_rows.append(dict(task=task, completed=len(rr), planned=10,
                              successes=sum(r['success'] for r in rr),
                              success_rate=sum(r['success'] for r in rr) / 10 if len(rr) == 10 else None,
                              fixed97_successes=sum(s['source_fixed97_success'] for s in ss),
                              global50_successes=sum(s['source_global50_success'] for s in ss),
                              full_successes=sum(s['source_full_success'] for s in ss)))
    result = dict(
        status='complete' if complete else 'incomplete',
        policy='Every rollout uses165 at plan1 and97 at every later plan; no outcome-dependent selection',
        manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        new_rollouts_complete=len(rows) - len(reused_specs), new_rollouts_planned=112,
        reused_rollouts_complete=len(reused_specs), reused_rollouts_planned=8,
        completed_cases=len(rows), total_cases=120, pending_cases=len(pending), pending=pending,
        policy_successes_on_completed=successes,
        policy_sr_on_completed=successes / len(rows) if rows else None,
        policy_successes_full120=successes if complete else None,
        policy_sr_full120=successes / 120 if complete else None,
        original_failed18=failed_counts, original_success102=success_counts,
        phases=phases, baselines_full120=baseline_all,
        paired_comparisons_on_completed=paired,
        compute_on_completed=dict(total_plans=total_plans, total_layer_calls=total_calls,
                                  plan_weighted_mean_layer_calls=total_calls / total_plans if total_plans else None,
                                  incremental_calls_same_length=68 * len(rows)),
        task_summary=task_rows, rows=rows,
        limitations=[
            'Partial completion order prioritizes previous failures; its SR is not the full120 SR.',
            'All120 frozen scenes have prior exposure; this is complete-cohort evaluation of a fixed rule, not held-out generalization.',
            'Eight identical first-plan policy rollouts are reused; new and reused provenance remain separate.',
            'Source baselines may use different GPU allocations; wall timings do not establish matched-hardware speedup.',
        ],
    )
    out = ROOT / 'results'
    write(out / 'RESULTS.json', result)

    fields = ['task', 'scene_id', 'scene_key', 'phase', 'status', 'source_kind',
              'source_fixed97_success', 'source_global50_success', 'source_full_success',
              'success', 'delta_vs_fixed97', 'steps', 'plans', 'total_layer_calls', 'mean_layer_calls',
              'incremental_calls_over97_same_length', 'total_planning_ms', 'rollout_wall_s',
              'episode_path', 'episode_sha256', 'video_path', 'video_sha256', 'pair_sha256']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for spec in sorted(all_scenes, key=lambda s: (s['task'], s['source_canonical_scene_id'])):
        r = by_key.get(scene_key(spec))
        if r is not None:
            writer.writerow(dict(r, status='complete'))
        else:
            writer.writerow(dict(task=spec['task'], scene_id=spec['source_canonical_scene_id'],
                scene_key=scene_key(spec), phase=spec['phase'], status='pending', source_kind='new',
                source_fixed97_success=spec['source_fixed97_success'],
                source_global50_success=spec['source_global50_success'],
                source_full_success=spec['source_full_success'], pair_sha256=spec['pair_sha256']))
    _atomic_text(out / 'EPISODES.csv', buffer.getvalue())

    lines = ['# 固定首次升级：完整120场景评测', '',
             '**规则：每条轨迹第1次 plan 用165，此后全部97；不根据轨迹成败选择策略。**', '',
             f"状态：{'完整' if complete else '进行中'}。新增完成 {result['new_rollouts_complete']}/112，复用8/8；合计 {len(rows)}/120。"]
    if complete:
        lines.append(f"完整成功率：**{successes}/120 = {successes/120:.2%}**。")
    else:
        lines += [f"已完成子集成功 {successes}/{len(rows)}；**完整120场景成功率尚未确定**。",
                  '先测试旧失败场景，因此当前子集比例不能代表整体；未测结果留空，不沿用固定97结果。']
    lines += ['', '|范围|完成|救回／保留成功|仍失败／变差|待测|', '|---|---:|---:|---:|---:|',
              f"|原固定97失败的18条|{failed_counts['completed']}/18|救回 {failed_counts['rescued']}|仍失败 {failed_counts['still_failed']}|{failed_counts['pending']}|",
              f"|原固定97成功的102条|{success_counts['completed']}/102|保留 {success_counts['retained']}|变差 {success_counts['harmed']}|{success_counts['pending']}|", '',
              f"本次优先补测的10条旧失败：完成 {phases['remaining_failures']['completed']}/10，救回 {phases['remaining_failures']['success']} 条。", '',
              '|完整120场景方法|成功数|成功率|', '|---|---:|---:|',
              '|原版 Full，300调用|105/120|87.50%|', '|global50，165调用|108/120|90.00%|',
              '|固定97|102/120|85.00%|',
              (f'|首次165、后续97|{successes}/120|{successes/120:.2%}|' if complete else
               '|首次165、后续97|尚未完成|尚未确定|'), '',
              '以下比较仅使用当前已完成的相同场景：', '',
              '|对照|配对场景数|首次升级成功|对照成功|仅首次升级成功|仅对照成功|SR差/百分点|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, comparison in paired.items():
        delta = comparison['delta_success_rate']
        lines.append(f"|{name}|{comparison['paired_scenes']}|{comparison['policy_successes']}|{comparison['baseline_successes']}|{comparison['policy_only_success']}|{comparison['baseline_only_success']}|{100*delta:.2f}|"
                     if delta is not None else f'|{name}|0|—|—|—|—|—|')
    lines += ['', '|任务|完成|首次升级成功|固定97／global50／Full（完整10例）|', '|---|---:|---:|---|']
    for r in task_rows:
        lines.append(f"|{r['task']}|{r['completed']}/10|{r['successes']}/{r['completed']}|{r['fixed97_successes']} / {r['global50_successes']} / {r['full_successes']}|")
    lines += ['', '每条实际轨迹只有一次升级，比同长度全97增加68次层调用。总调用还取决于轨迹长度；诊断I/O及不同硬件分配下的墙钟耗时不能直接作为同机加速比。', '',
              '这是已使用过的120个开发场景上的完整固定规则评测；不把事后挑选窗口的109/120当作本策略结果。', '',
              '|任务／原场景|来源|原97|首次升级|plan数|平均调用|视频|', '|---|---|---|---|---:|---:|---|']
    for r in rows:
        baseline = '成功' if r['source_fixed97_success'] else '失败'
        label = ('保留成功' if r['source_fixed97_success'] else '救回') if r['success'] else (
            '变差' if r['source_fixed97_success'] else '仍失败')
        lines.append(f"|{r['task']} / {r['scene_id']}|{'新增' if r['source_kind']=='new' else '复用'}|{baseline}|{label}|{r['plans']}|{r['mean_layer_calls']:.2f}|[视频]({r['video_path']})|")
    lines += ['', '[完整数据](RESULTS.json) · [全部120场景逐例表，未测结果留空](EPISODES.csv)', '']
    _atomic_text(out / 'REPORT_ZH.md', '\n'.join(lines))
    return result


if __name__ == '__main__':
    result = analyze()
    print(result['status'], result['completed_cases'], '/', result['total_cases'],
          'rescues', result['original_failed18']['rescued'],
          'harms', result['original_success102']['harmed'], flush=True)
