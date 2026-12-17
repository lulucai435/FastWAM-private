"""Validate completed rollouts and summarize actual call counts as runs finish."""
from collections import Counter
from common import ROOT, cases, load_episode, protocol, write


def analyze():
    rows = []
    for task in protocol()['tasks']:
        for spec in cases(task):
            episode = load_episode(task, 'search', spec['case_id'])
            if episode is None:
                continue
            rows.append(dict(task=task, arm=spec['arm'], success=episode['success'],
                             scene=episode['canonical_scene_id'], plans=episode['replans'],
                             budgets=dict(Counter(p['budget'] for p in episode['plans'])),
                             calls=episode['total_layer_calls'], elapsed_s=episode['rollout_wall_s']))
    write(ROOT/'results/RESULTS.json',dict(completed=len(rows),rows=rows))
    lines = ['# 仿真按阶段切换预算试跑', '', f"完成 {len(rows)}/{protocol()['maximum_rollouts']} 条。每任务一个配对场景。", '',
             '| 任务 | 组别 | 成功 | 70 / 97 / 150 plan 数 | 总重算次数 |',
             '|---|---|---:|---|---:|']
    for r in rows:
        counts = ' / '.join(str(r['budgets'].get(b,0)) for b in (70,97,150))
        lines.append(f"| {r['task']} | {r['arm']} | {int(r['success'])} | {counts} | {r['calls']} |")
    path = ROOT/'results/REPORT_ZH.md'
    path.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    analyze()
