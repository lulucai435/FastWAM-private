"""Incremental full-grid outcomes; independent unit remains the source scene."""
from common import ROOT,read,write,sha,protocol,cases,load_episode,source_for_spec

def summarize(spec,row,baseline,source):
    budget=[p['budget'] for p in row['plans']]
    high=[i+1 for i,b in enumerate(budget) if b==165]
    return dict(task=spec['task'],cohort_id=spec['scene_id'],cohort_name=spec['cohort_name'],
        source_canonical_scene_id=spec['source_canonical_scene_id'],scene_seed=spec['scene_seed'],
        start_plan1=spec['start']+1,width=spec['width'],source=source,
        baseline_success=baseline['success'],success=row['success'],
        delta_success=int(row['success'])-int(baseline['success']),
        reached=spec['start']<len(budget),executed_high_plan_numbers1=high,
        plans=len(budget),steps=row['steps'],total_layer_calls=sum(budget),
        additional_calls_at_same_length=68*len(high),mean_layer_calls=sum(budget)/len(budget),
        video_path=row['video_path'],video_sha256=row['video_sha256'],
        baseline_source=spec['source_control'],
        total_planning_ms=row.get('total_planning_ms'),rollout_wall_s=row.get('rollout_wall_s'),
        total_observer_ms=row.get('total_observer_ms'),diagnostic_io_ms=row.get('diagnostic_io_ms'))

def analyze():
    declared=read(ROOT/'CASES.json');rows=[];pending=[];new=0
    for task in protocol()['tasks']:
        for spec in cases(task):
            row=load_episode(task,'search',spec['case_id'])
            if row is None:pending.append(dict(task=task,case_id=spec['case_id'],cohort_id=spec['scene_id'],plan1=spec['start']+1));continue
            low=source_for_spec(spec)
            path=ROOT/'runs'/task/'search'/'episodes'/f"{spec['case_id']:04d}.json"
            rows.append(summarize(spec,row,low,dict(kind='new',path=str(path),sha256=sha(path))))
            new+=1
    for spec in declared['existing_interventions']:
        row=source_for_spec(spec,'source_intervention');low=source_for_spec(spec)
        rows.append(summarize(spec,row,low,dict(kind='reused',**spec['source_intervention'])))
    rows.sort(key=lambda r:(r['cohort_id'],r['start_plan1']))
    assert len({(r['cohort_id'],r['start_plan1']) for r in rows})==len(rows)
    result=dict(status='complete' if not pending else 'incomplete',new_rollouts_complete=new,
        new_rollouts_planned=declared['expected_new_count'],reused_windows=len(declared['existing_interventions']),
        grid_complete=len(rows),grid_planned=declared['expected_grid_count'],independent_scenes=5,
        pending_cases=len(pending),pending=pending,rows=rows,
        scope='Outcome-selected five-scene timing-label discovery; not automatic policy SR or speed validation')
    write(ROOT/'results/RESULTS.json',result)
    lines=['# 同场景单次升预算的时刻对照','',
        f"已完成新增 {new}/{declared['expected_new_count']} 条，引用旧窗口 {len(declared['existing_interventions'])} 条；完整网格 {len(rows)}/35。",'',
        '5 个已暴露开发场景，每个测试第 2～8 次 plan 中恰好一次升到165，其余97；所有新窗口都会运行。窗口不是独立初始场景，也不是自动触发策略。','',
        '|场景|固定97|p2|p3|p4|p5|p6|p7|p8|','|---|---|---|---|---|---|---|---|---|']
    for spec in declared['scenes']:
        cell=[]
        for p in range(2,9):
            r=next((r for r in rows if r['cohort_id']==spec['scene_id'] and r['start_plan1']==p),None)
            if r is None:cell.append('待运行')
            else:
                name={1:'救回',-1:'变差',0:'均成功' if r['success'] else '均失败'}[r['delta_success']]
                cell.append(name+('（引用）' if r['source']['kind']=='reused' else '')+('／未到达' if not r['reached'] else ''))
        lines.append('|'+spec['cohort_name']+'|'+('成功' if spec['source_fixed97_success'] else '失败')+'|'+'|'.join(cell)+'|')
    lines+=['','每次实际升级增加68层调用；总rollout调用还受轨迹长度影响。执行前冻结的信号预测见 FROZEN_PREDICTIONS.json，预测不参与窗口执行或筛选。',
            '原始输入、动作、物理阶段观察与视频均保留；升级前含当前输入/物理状态严格匹配旧全97对照。新增实际臂关节诊断字段独立保存，不改变冻结stage_observation或其SHA。','',
            '[逐窗口数据](RESULTS.json)']
    (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    return result
if __name__=='__main__':
    value=analyze();print(value['status'],value['new_rollouts_complete'],value['pending_cases'])
