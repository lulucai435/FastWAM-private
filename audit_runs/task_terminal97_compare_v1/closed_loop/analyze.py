"""Report the paired screen incrementally, including realized calls."""
from collections import defaultdict
from common import ROOT, cases, load_episode, protocol, write


def analyze():
    paths = defaultdict(dict)
    design = protocol()
    for task in design['tasks']:
        for spec in cases(task):
            row = load_episode(task,'search',spec['case_id'])
            if row is not None:
                paths[(task,spec['scene_id'])][spec['arm']] = {
                    k:row[k] for k in ('success','replans','total_layer_calls','rollout_wall_s')}
    rows = [dict(task=task,scene=i,arms=arms) for (task,i),arms in paths.items()]
    complete = sum(len(r['arms']) for r in rows)
    write(ROOT/'results/RESULTS.json',dict(completed=complete,rollouts=rows))
    lines = ['# 同一计算量下三种 97 表的闭环试跑','',
             f"已完成 {complete}/{design['maximum_rollouts']} 条。以下成功数只统计三组都已完成的配对场景。",'',
             '| 任务 | 场景数 | 冻结共享 | 新共享 | 任务专属 |','|---|---:|---:|---:|---:|']
    for task in design['tasks']:
        pairs = [r['arms'] for r in rows if r['task']==task and len(r['arms'])==3]
        wins = [sum(row[arm]['success'] for row in pairs) for arm in design['arms']]
        lines.append(f"| {task} | {len(pairs)} | "+' | '.join(map(str,wins))+' |')
    (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    analyze()
