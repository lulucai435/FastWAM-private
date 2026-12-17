"""Summarize adjacent paired runs without rehashing accumulated videos on every plan."""
import argparse
from collections import Counter
import fcntl
from statistics import median
from common import ROOT, cases, episode_path, protocol, read, sha, write


def summarize_run(task, spec):
    path = episode_path(task, 'search', spec['case_id'])
    if not path.is_file():
        return None
    row = read(path)
    assert row['manifest_sha256'] == sha(ROOT/'MANIFEST.json') and row['case']==spec
    plans = row['plans']
    budgets = Counter(p['budget'] for p in plans)
    assert len(plans)==row['replans']>0 and sum(b*n for b,n in budgets.items())==row['total_layer_calls']
    assert set(budgets)<={70,97,150} and budgets[150]<=3
    assert not any(p['diagnostic_state_used_for_decision'] for p in plans) or spec['arm']=='stage_budget'
    return dict(scene=spec['scene_id'], arm=spec['arm'], success=row['success'], plans=len(plans),
                calls=row['total_layer_calls'], budgets=dict(budgets),
                warm_model_and_selector_ms=median(p['selection_and_model_ms'] for p in plans),
                wall_s=row['rollout_wall_s'], warmup_ms=row['warmup_ms'])


def table(lines,label,rows,arms):
    by_scene = {}
    for row in rows:
        key = row['task'],row['scene']
        by_scene.setdefault(key,{})[row['arm']] = row
    pairs = [s for s in by_scene.values() if set(s)==set(arms)]
    lines += ['', f'## {label}', '',
              f'四组都完成的场景 {len(pairs)}/{len(by_scene)}（已开始的场景）。', '',
              '| 组别 | 已完成 | 成功（共同场景） | 相对固定97救回／退化 | 总重算（共同场景） | 平均每 plan 重算 |',
              '|---|---:|---:|---:|---:|---:|']
    for arm in arms:
        stats = [s[arm] for s in pairs]
        count = sum(r['arm']==arm for r in rows)
        wins = sum(r['success'] for r in stats)
        flip = [r['success']-s['fixed97']['success'] for r,s in zip(stats,pairs)]
        calls = sum(r['calls'] for r in stats)
        nplans = sum(r['plans'] for r in stats)
        mean = f'{calls/nplans:.2f}' if nplans else '—'
        lines.append(f"| {arm} | {count} | {wins}/{len(pairs)} | {flip.count(1)}／{flip.count(-1)} | {calls} | {mean} |")


def analyze(task):
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    rows = [r for s in cases(task) if (r:=summarize_run(task,s)) is not None]
    write(out/f'{task}.json',dict(task=task,completed=len(rows),rows=rows))
    aggregate()


def aggregate():
    design = protocol()
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    with (out/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        groups = {task:[dict(task=task,**row) for row in read(out/f'{task}.json')['rows']]
                  for task in design['tasks'] if (out/f'{task}.json').is_file()}
        all_rows = [r for rows in groups.values() for r in rows]
        write(out/'RESULTS.json',dict(completed=len(all_rows),target=design['maximum_rollouts'],rows=all_rows))
        lines = ['# 阶段预算闭环成功率','',
                 f"已完成 {len(all_rows)}/{design['maximum_rollouts']} 条 rollout。",
                 '首次 plan 全部用 97。动态组每次选 70、97 或 150，每条至多三次 150。',
                 '三个动态组使用逐格相同的预算表。动作与 RGB 组的预算选择只读策略正常输入。',
                 '仿真阶段组使用物理接触与距离规则。识别器组用上一段动作与当前本体状态，RGB 组还用当前及上一帧图像。']
        table(lines,'合计',all_rows,design['arms'])
        for task in design['tasks']:
            table(lines,task,groups.get(task,[]),design['arms'])
        temp = out/'REPORT_ZH.tmp'
        temp.write_text('\n'.join(lines)+'\n')
        temp.replace(out/'REPORT_ZH.md')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',nargs='?',choices=protocol()['tasks'])
    task = parser.parse_args().task
    analyze(task) if task else aggregate()
