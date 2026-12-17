"""Real per-plan choices, matched scenes, actual costs and pilot SR."""
import argparse
import importlib.util
import csv
import io
from run_common import ROOT,HISTORICAL,METHODS,read,write,sha,load_episode,episode_path

spec=importlib.util.spec_from_file_location('_dynamic_pilot_stats',HISTORICAL/'analyze.py')
stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)


def main(final):
    protocol=read(ROOT/'PROTOCOL.json');tasks=protocol['tasks'];n=protocol['episodes_per_task_method']
    rows={m:[] for m in METHODS};missing=[];pins={}
    for method in METHODS:
        for task in tasks:
            for i in range(n):
                row=load_episode(task,method,i)
                if row is None:missing.append(dict(method=method,task=task,episode_id=i));continue
                rows[method].append(row);p=episode_path(task,method,i);pins[str(p)]=sha(p)
    assert not final or not missing
    summary={m:stats.method_summary(rows[m],tasks,n) for m in METHODS}
    for m,s in summary.items():
        plans=[p for r in rows[m] for p in r['plans']]
        s['actual_mean_calls']=sum(p['layer_calls'] for p in plans)/len(plans) if plans else None
        s['episodes_with_budget_switches']=sum(len({p['budget'] for p in r['plans']})>1 for r in rows[m])
        s['within_episode_switch_count']=sum(sum(a['budget']!=b['budget'] for a,b in zip(r['plans'],r['plans'][1:])) for r in rows[m])
        s['feature_gpu_ms']=stats.numeric_summary([p['feature_gpu_ms'] for p in plans])
        s['selector_cpu_ms']=stats.numeric_summary([p['selector_cpu_ms'] for p in plans])
    comparisons=[]
    for m in ('baseline','motion','random','fixed97','fixed165'):
        c=stats.paired_comparison('world_action',m,rows,tasks,n)
        a,b=summary['world_action']['actual_mean_calls'],summary[m]['actual_mean_calls']
        c['realized_mean_calls_delta']=a-b if a is not None and b is not None else None
        c['equal_realized_budget']=a is not None and b is not None and abs(a-b)<1e-9
        comparisons.append(c)
    out=ROOT/'results' if final else ROOT/'results/partial';out.mkdir(parents=True,exist_ok=True)
    result=dict(complete=not missing,formal_result=final and not missing,exploratory_pilot=True,
        dynamic_budget_measured=True,completed_new_rollouts=sum(map(len,rows.values())),expected_new_rollouts=120,
        tasks=tasks,methods=summary,comparisons=comparisons,missing=missing,limitations=protocol['limitations'],
        cost_interpretation=protocol['online_budget'],manifest_sha256=sha(ROOT/'MANIFEST.json'))
    write(out/'RESULTS.json',result);write(out/'PROVENANCE.json',dict(files=pins))
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    writer.writerow(['task','method','episode','success','plans','mean_calls','budgets','total_plan_ms'])
    for m in METHODS:
        for r in rows[m]:
            writer.writerow([r['task'],m,r['episode_id'],int(r['success']),r['replans'],sum(p['layer_calls'] for p in r['plans'])/r['replans'],','.join(str(p['budget']) for p in r['plans']),sum(p['wall_ms'] for p in r['plans'])])
    (out/'EPISODES.csv').write_text(stream.getvalue())
    lines=['# 每次 inference 动态预算：闭环 pilot','',f"完成 {result['completed_new_rollouts']}/120；完整状态 {result['complete']}。",'',
        '每次plan仅执行一次33次公共前缀，用当前信息决定97或165，再运行一个后缀。固定档也使用相同分段后端。', '',
        '| 方法 | 成功/完成 | 实际平均层调用 | 平均plan毫秒 | 发生预算切换的episode |', '|---|---:|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.3f}'
    for m,s in summary.items():lines.append(f"| {m} | {s['successes']}/{s['episodes']} | {fmt(s['actual_mean_calls'])} | {fmt(s['planning_wall_ms']['mean'])} | {s['episodes_with_budget_switches']} |")
    lines+=['','四个已曝光任务、每方法20个场景，属于开发pilot。固定阈值的在线实际花费可能漂移；实际成本不匹配时不能宣称等预算收益。',
        'world_action与baseline/random/motion的SR配对区间、实际成本差、特征GPU耗时和CPU选择耗时见RESULTS.json。总plan耗时包含实际信号提取、传输和选择开销。',
        '逐plan预算序列保存在EPISODES.csv及各episode的plans.jsonl；动态切换本身不证明世界—动作信号有效。','']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines))
    if final:write(out/'COMPLETE.json',dict(files={str(out/n):sha(out/n) for n in ('RESULTS.json','REPORT_ZH.md','EPISODES.csv','PROVENANCE.json')},manifest_sha256=sha(ROOT/'MANIFEST.json')))
    print('DYNAMIC_SR_ANALYSIS',result['completed_new_rollouts'],str(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');main(parser.parse_args().final)
