"""Report closed-loop results on shared scenes and macro-average across tasks."""
import argparse
from collections import Counter, defaultdict
import fcntl
from statistics import mean
from common import ROOT, cases, episode_path, protocol, read, sha, write

ARM_NAMES = {'shared50': '50 任务共享 97', 'task97': '任务专属 97'}


def compare_schedules(bank, tasks):
    assert set(bank['by_task']) == set(tasks)

    def refresh_positions(entry):
        mask = entry['mask']
        assert len(mask) == 10 and all(len(row) == 30 for row in mask)
        assert all(type(skip) is bool for row in mask for skip in row)
        positions = {(step, layer) for step, row in enumerate(mask)
                     for layer, skip in enumerate(row) if not skip}
        assert len(positions) == 97
        return positions

    shared = bank['shared50']
    baseline = refresh_positions(shared)
    relocated = {}
    for task in tasks:
        entry = bank['by_task'][task]
        current = refresh_positions(entry)
        count = len(current - baseline)
        assert count == len(baseline - current)
        assert 2 * count == len(current ^ baseline)
        assert (count == 0) == (entry['mask_sha256'] == shared['mask_sha256'])
        relocated[task] = count
    identical = sum(count == 0 for count in relocated.values())
    different = sum(count > 0 for count in relocated.values())
    assert identical + different == len(tasks)
    return dict(identical=identical, different=different, relocated_by_task=relocated)


def summarize_run(task, spec):
    path = episode_path(task, 'search', spec['case_id'])
    if not path.is_file():
        return None
    episode = read(path)
    assert episode['manifest_sha256'] == sha(ROOT/'MANIFEST.json') and episode['case'] == spec
    trace = episode['plans']
    counts = Counter(plan['budget'] for plan in trace)
    assert len(trace) == episode['replans'] > 0
    assert set(counts) == {97} and all(p['layer_calls'] == 97 for p in trace)
    assert sum(b*n for b,n in counts.items()) == episode['total_layer_calls']
    assert all(not plan['decision']['diagnostic_state_used_for_decision'] for plan in trace)
    return dict(task=task, scene=spec['scene_id'], arm=spec['arm'], success=episode['success'],
                plans=len(trace), calls=episode['total_layer_calls'], budgets=dict(counts),
                mask_sha256=trace[0]['mask_sha256'], scene_seed=episode['scene_seed'],
                pair_sha256=episode['pair_sha256'], video_sha256=episode['video_sha256'], video_path=episode['video_path'],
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
    for scene in pairs:
        assert len({row['pair_sha256'] for row in scene.values()}) == 1
    stats = {}
    for arm in arms:
        per_task = defaultdict(list)
        rescued = lost = calls = plans = 0
        time_ms = 0.
        for scene in pairs:
            r = scene[arm]
            per_task[r['task']].append(int(r['success']))
            gain = r['success'] - scene['shared50']['success']
            rescued += int(gain==1)
            lost += int(gain==-1)
            calls += r['calls']
            plans += r['plans']
            time_ms += r['model_selector_ms']
        stats[arm] = dict(completed=totals[arm], paired_sr=sum(sum(v) for v in per_task.values())/len(pairs) if pairs else None, paired_success=sum(sum(v) for v in per_task.values()),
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
            ('旧任务',design['legacy_tasks']), ('新增任务',design['expansion_tasks']), ('全部任务',design['tasks']))}
        individual = {task:summarize_group(rows,[task],design) for task in design['tasks']}
        bank_path = ROOT/'SCHEDULES.json'
        masks = compare_schedules(read(bank_path), design['tasks']) if bank_path.is_file() else None
        write(out/'RESULTS.json',dict(completed=len(rows),target=design['maximum_rollouts'],
                                      groups=groups,by_task=individual,rows=rows,mask_comparison=masks))
        lines = ['# 第二步自由选层的固定 97 执行表：50 任务闭环成功率','',f"已完成 {len(rows)}/{design['maximum_rollouts']} 条闭环轨迹。",
                 f"共 {len(design['tasks'])} 个任务，含旧任务 {len(design['legacy_tasks'])} 个、新增任务 {len(design['expansion_tasks'])} 个。",
                 '两组均取消第二个去噪步强制刷新前三层，固定每个 plan 刷新 97 次，比较共享表与每任务一张表。两组都完成的场景才计入配对成功率、救回和计算量。',
                 '每组先计算各任务已配对场景的成功率，再在有配对场景的任务间等权平均。救回和退化均相对 50 任务共享表。',
                 '每 plan 延迟包括模型和选择器，排除图预热、渲染和诊断日志。']
        if masks is None:
            lines.extend(['', '执行表仍在校准。生成后将列出与共享表完全相同的任务数，以及各任务更换的重算位置数。'])
        else:
            lines.extend(['', '## 执行表差异', '',
                          f"有 {masks['identical']} 个任务的专属执行表与共享表逐位相同，"
                          f"其余 {masks['different']} 个任务的重算位置有调整。",
                          '每张执行表都重算 97 个位置。移出一个旧位置、移入一个新位置，计作更换 1 个位置。各任务的更换数列在任务标题中。'])
        for label in ('新增任务','旧任务','全部任务'):
            table(lines,label,groups[label])
        for task, group in individual.items():
            title = f"{task}（更换 {masks['relocated_by_task'][task]}/97 个重算位置）" if masks else task
            table(lines,title,group)
        temp = out/'REPORT_ZH.tmp'
        temp.write_text('\n'.join(lines)+'\n')
        temp.replace(out/'REPORT_ZH.md')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',nargs='?',choices=protocol()['tasks'])
    parser.add_argument('--verify-complete',action='store_true')
    args=parser.parse_args()
    if args.task:
        analyze(args.task)
    else:
        aggregate()
    if args.verify_complete:
        results = read(ROOT/'results/RESULTS.json')
        assert results['completed'] == results['target'] == 1000
        for arm in protocol()['arms']:
            summary = results['groups']['全部任务']['arms'][arm]
            assert summary['completed'] == summary['paired_scenes'] == 500, (arm, summary)
            assert summary['paired_tasks'] == 50 and summary['calls_per_plan'] == 97
        for task in protocol()['tasks']:
            receipt = read(ROOT/'jobs'/task/'COMPLETE.json')
            assert receipt['manifest_sha256'] == sha(ROOT/'MANIFEST.json') and receipt['rollouts'] == 20
            assert receipt['result_sha256'] == sha(ROOT/'results'/f'{task}.json')
        print('CLOSED_LOOP_VERIFIED 1000 episodes, 500 paired scenes, 50 tasks', flush=True)
