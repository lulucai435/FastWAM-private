"""Incremental, descriptive paired SR/cost report for all 18 declared rollouts."""
from collections import defaultdict
from common import ROOT, cases, protocol, read, write, sha, episode_path


def analyze():
    episodes = []
    manifest = sha(ROOT / 'MANIFEST.json') if (ROOT / 'MANIFEST.json').exists() else None
    for task in protocol()['tasks']:
        for spec in cases(task):
            path = episode_path(task, 'search', spec['case_id'])
            if path.exists():
                r = read(path)
                assert r['manifest_sha256'] == manifest and r['case'] == spec
                episodes.append(r)
    lookup = {(r['task'],r['canonical_scene_id'],r['case']['arm']):r for r in episodes}
    arms = {}
    for arm in protocol()['arms']:
        rows = [r for r in episodes if r['case']['arm'] == arm]
        n, successes = len(rows), sum(r['success'] for r in rows)
        plans = sum(r['replans'] for r in rows)
        pairs = [(lookup.get((r['task'],r['canonical_scene_id'],'fixed97')),r) for r in rows]
        pairs = [(a,b) for a,b in pairs if a is not None]
        arms[arm] = dict(completed=n,expected=6,successes=successes,
            success_rate=successes/n if n else None,
            triggered=sum(r['triggered'] for r in rows),
            total_plans=plans,total_layer_calls=sum(r['total_layer_calls'] for r in rows),
            mean_layer_calls_per_plan=sum(r['total_layer_calls'] for r in rows)/plans if plans else None,
            total_selection_and_model_ms=sum(r['total_selection_and_model_ms'] for r in rows),
            total_selector_ms=sum(r['total_selector_ms'] for r in rows),
            paired_rescues=sum(not a['success'] and b['success'] for a,b in pairs),
            paired_harms=sum(a['success'] and not b['success'] for a,b in pairs),
            trigger_plans_index0=[r['trigger_plan'] for r in rows],
            mean_selector_ms=sum(r['total_selector_ms'] for r in rows)/plans if plans else None)
    comparisons=[]
    for task in protocol()['tasks']:
        for scene in range(protocol()['scenes_per_task']):
            row=dict(task=task,scene_id=scene,arms={})
            for arm in protocol()['arms']:
                r=lookup.get((task,scene,arm))
                row['arms'][arm]=None if r is None else {k:r[k] for k in (
                    'scene_seed','success','replans','triggered','trigger_plan','total_layer_calls',
                    'total_selector_ms','total_selection_and_model_ms','rollout_wall_s','warmup_ms','video_path')}
            comparisons.append(row)
    result=dict(status='complete' if len(episodes)==18 else 'running_or_prepared',
                completed_rollouts=len(episodes),pending_cases=18-len(episodes),
                expected_rollouts=18,manifest_sha256=manifest,arms=arms,scenes=comparisons,
                interpretation='Six prospective expert-admitted scenes; privileged stage proxy, not trained WAM signal. '
                               'Interim arms have unequal completed denominators; no early outcome stopping. '
                               'Missed triggers retained. Same upgrade count does not guarantee same rollout length/cost.')
    write(ROOT/'results/RESULTS.json',result)
    lines=['# 技能阶段单次升级：前瞻实验进度与结果','',
           f"完成 **{len(episodes)}/18**。两个任务各3个新场景，所有首plan97；每个动态分支最多一次165。",'',
           '阶段使用当前模拟器状态和因果历史的固定规则；不是已训练的WAM信号。未触发仍保留，不按成败重选场景。','',
           '| 分支 | 完成 | 成功 | 触发次数 | 对97救回 | 对97伤害 | 每plan平均blocks | 选择器ms/plan |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return '-' if v is None else f'{v:.3f}'
    for arm,s in arms.items():
        lines.append(f"| {arm} | {s['completed']}/6 | {s['successes']} | {s['triggered']} | "
                     f"{s['paired_rescues']} | {s['paired_harms']} | {fmt(s['mean_layer_calls_per_plan'])} | {fmt(s['mean_selector_ms'])} |")
    lines+=['','进行中的分支完成数可能不同，不比较未配齐样本的成功率。首次模型warmup和诊断I/O包含在rollout wall中；'
            '选择器+模型耗时另记，后者不含图像预处理、warmup与诊断写盘。','',
            '| 任务 | 新场景 | 分支 | seed | 成功 | plan数 | 升级plan（从1起） | 总blocks | 选择器+模型秒 |',
            '|---|---:|---|---:|---|---:|---:|---:|---:|']
    for c in comparisons:
        for arm,r in c['arms'].items():
            if r is None:continue
            trigger='未触发' if r['trigger_plan'] is None else str(r['trigger_plan']+1)
            lines.append(f"| {c['task']} | {c['scene_id']} | {arm} | {r['scene_seed']} | {r['success']} | "
                         f"{r['replans']} | {trigger} | {r['total_layer_calls']} | {r['total_selection_and_model_ms']/1000:.3f} |")
    lines+=['','若交互组都在第2次plan触发，当前结果仍无法区分阶段选择与固定早期升级；应另做固定位置对照。',
            '没有新增固定165/global50或随机预算组，因此本试验不能据此声称超过global50或随机分配。','']
    (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines))
    return result


if __name__=='__main__':
    r=analyze();print(r['completed_rollouts'], '/', r['expected_rollouts'])
