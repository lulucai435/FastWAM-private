"""Report closed-loop results on shared scenes and macro-average across tasks."""
import argparse
from collections import Counter, defaultdict
import fcntl
from statistics import mean
from common import ROOT, cases, episode_path, protocol, read, sha, write

ARM_NAMES = {'fixed97': '固定 97', 'stage_budget': '仿真物理阶段'}


def summarize_run(task, spec):
    path = episode_path(task, 'search', spec['case_id'])
    if not path.is_file():
        return None
    episode = read(path)
    assert episode['manifest_sha256'] == sha(ROOT/'MANIFEST.json') and episode['case'] == spec
    trace = episode['plans']
    counts = Counter(plan['budget'] for plan in trace)
    assert len(trace) == episode['replans'] > 0
    assert trace[0]['budget'] == 97 and set(counts) <= {70,97,150} and counts[150] <= 3
    assert sum(b*n for b,n in counts.items()) == episode['total_layer_calls']
    privileged = spec['arm'] == 'stage_budget'
    assert all(plan['decision']['privileged_state_used'] == privileged for plan in trace)
    assert all((plan['stage_observation'] is not None) == privileged for plan in trace)
    return dict(task=task, scene=spec['scene_id'], arm=spec['arm'], success=episode['success'],
                plans=len(trace), calls=episode['total_layer_calls'], budgets=dict(counts),
                model_selector_ms=episode['total_selection_and_model_ms'],
                wall_s=episode['rollout_wall_s'], warmup_ms=episode['warmup_ms'])


def summarize_group(rows, tasks, design):
    arms = design['arms']
    task_set = set(tasks)
    scenes = defaultdict(dict)
    totals = Counter()
    for row in rows:
        if row['task'] in task_set:
            scenes[row['task'],row['scene']][row['arm']] = row
            totals[row['arm']] += 1
    pairs = [scene for scene in scenes.values() if set(scene)==set(arms)]
    stats = {}
    for arm in arms:
        per_task = defaultdict(list)
        rescued = lost = calls = plans = 0
        time_ms = 0.
        for scene in pairs:
            r = scene[arm]
            per_task[r['task']].append(int(r['success']))
            gain = r['success'] - scene['fixed97']['success']
            rescued += int(gain==1)
            lost += int(gain==-1)
            calls += r['calls']
            plans += r['plans']
            time_ms += r['model_selector_ms']
        stats[arm] = dict(completed=totals[arm], paired_success=sum(sum(v) for v in per_task.values()),
                          paired_scenes=len(pairs), paired_tasks=len(per_task), rescued=rescued, lost=lost,
                          macro_sr=mean(mean(v) for v in per_task.values()) if per_task else None,
                          calls=calls, calls_per_plan=calls/plans if plans else None,
                          model_selector_ms_per_plan=time_ms/plans if plans else None)
    return dict(target_scenes=len(tasks)*design['scenes_per_task'], tasks=len(tasks), arms=stats)


def table(lines,label,group):
    lines += ['', f'## {label}', '',
              '| 组别 | rollout 完成数 | 配对成功／配对场景／目标场景 | 已配对任务／目标任务 | 任务平均 SR | 救回／退化 | 总重算 | 每 plan 重算 | 每 plan 模型＋选择器 ms |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in group['arms'].items():
        rate = '—' if r['macro_sr'] is None else f"{r['macro_sr']*100:.1f}%"
        calls = '—' if r['calls_per_plan'] is None else f"{r['calls_per_plan']:.2f}"
        latency = '—' if r['model_selector_ms_per_plan'] is None else f"{r['model_selector_ms_per_plan']:.2f}"
        lines.append(f"| {ARM_NAMES[arm]} | {r['completed']} | {r['paired_success']}/{r['paired_scenes']}/{group['target_scenes']} | "
                     f"{r['paired_tasks']}/{group['tasks']} | {rate} | {r['rescued']}/{r['lost']} | {r['calls']} | {calls} | {latency} |")


def analyze(task):
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    rows = [r for spec in cases(task) if (r:=summarize_run(task,spec)) is not None]
    write(out/f'{task}.json',dict(task=task,completed=len(rows),rows=rows))
    aggregate()


def aggregate():
    design = protocol()
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    with (out/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows = [r for task in design['tasks'] if (out/f'{task}.json').exists()
                for r in read(out/f'{task}.json')['rows']]
        groups = {name:summarize_group(rows,tasks,design) for name,tasks in (
            ('新增任务',design['expansion_tasks']), ('旧任务',design['legacy_tasks']), ('物理角色已映射任务',design['tasks']),)}
        individual = {task:summarize_group(rows,[task],design) for task in design['tasks']}
        write(out/'RESULTS.json',dict(completed=len(rows),target=design['maximum_rollouts'],
                                      groups=groups,by_task=individual,rows=rows))
        lines = ['# 仿真物理阶段预算闭环成功率', '',
                 f"已完成 {len(rows)}/{design['maximum_rollouts']} 条闭环轨迹，覆盖 {len(design['tasks'])} 个角色映射任务。",
                 '两组取同一批场景。每条首个 plan 用 97，阶段组在后续 plan 选择 70、97 或 150，最多三次 150。',
                 '阶段组使用当前和历史物理接触与距离，固定 97 组按常规策略输入执行。模型＋选择器延迟包含阶段组的物理观测耗时。',
                 '每组先计算各任务已配对场景的成功率，再在有配对场景的任务间等权平均。救回和退化均相对固定 97。']
        for label in ('新增任务','旧任务','物理角色已映射任务'):
            table(lines,label,groups[label])
        for task, group in individual.items():
            table(lines,task,group)
        temp = out/'REPORT_ZH.tmp'
        temp.write_text('\n'.join(lines)+'\n')
        temp.replace(out/'REPORT_ZH.md')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',nargs='?',choices=protocol()['tasks'])
    args=parser.parse_args()
    if args.task:
        analyze(args.task)
    else:
        aggregate()
