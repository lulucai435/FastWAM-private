"""Report a stopped signal experiment or the complete prespecified SR pilot."""
import numpy as np
from common import ROOT,protocol,read,write,sha,read_episode

def main():
    status=read(ROOT/'analysis/OUTCOME.json')['status'];out=ROOT/'results';out.mkdir(exist_ok=True)
    lines=['# 跨 plan 世界—动作计算价值实验','',f'实验状态：`{status}`。','',
        '每次 inference 根据当前动作查询读取当前／上一 plan 世界表征的差异，在97与165档之间选择；ACS修正表负责执行预算。',
        '完整计算300档仅用于teacher标签；环境始终执行teacher165。第一plan及历史失效时动态策略回退165。','',
        '先冻结52个新场景：每任务训练3、校准1、确认2、SR5、额外确认2。训练和模型选择不读取确认集。',
        '相同预算直方图的排序诊断是离线分析；实际部署只用冻结阈值，不读取未来plan。','']
    receipts={};summary={}
    for name in ('deployment/TRAIN_REPORT.json','analysis/BENCHMARK.json','analysis/CONFIRM.json','analysis/CONFIRM_EXTRA.json'):
        p=ROOT/name
        if p.exists():
            receipts[str(p)]=sha(p);summary[name]=read(p)
            lines += [f'详细结果：[{name}](../{name})。','']
    if status=='pilot_complete':
        rows={m:[read_episode(t,m,i) for t in protocol()['tasks'] for i in range(6,11)] for m in protocol()['methods']}
        table={}
        lines += ['| 方法 | SR | 平均calls/plan | 每episode平均plan耗时(ms) | 165档占比 |','|---|---:|---:|---:|---:|']
        for method,episodes in rows.items():
            assert len(episodes)==20 and all(episodes)
            plans=[p for e in episodes for p in e['plans']]
            value=dict(successes=sum(e['success'] for e in episodes),episodes=20,
                mean_calls=float(np.mean([p['budget'] for p in plans])),
                mean_episode_plan_ms=float(np.mean([np.mean([p['wall_ms'] for p in e['plans']]) for e in episodes])),
                high_fraction=float(np.mean([p['budget']==165 for p in plans])),
                history_invalid=sum(not p['history_valid'] for p in plans),replans=len(plans))
            table[method]=value
            lines += [f"| {method} | {value['successes']}/20 | {value['mean_calls']:.2f} | {value['mean_episode_plan_ms']:.2f} | {value['high_fraction']:.1%} |"]
        comparisons={}
        for other in ('simple','random','fixed138','fixed165'):
            difference=np.asarray([int(a['success'])-int(b['success']) for a,b in zip(rows['temporal'],rows[other])]).reshape(4,5)
            rng=np.random.default_rng(20261110);boot=[]
            for _ in range(1000):
                boot.append(np.mean([difference[t,rng.integers(5,size=5)].mean() for t in rng.integers(4,size=4)]))
            gap=table['temporal']['mean_calls']-table[other]['mean_calls']
            comparisons[other]=dict(paired_SR_delta=float(difference.mean()),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                calls_gap=gap,approximately_matched_cost=abs(gap)<=1.)
        summary['pilot']=dict(methods=table,comparisons=comparisons)
        lines+=['','仅每方法20个rollout；不作非劣效或未知任务泛化结论。实际计算量相差超过1 call/plan的比较不称为近似等预算。']
    else:lines+=['本次未进入完整SR pilot；不能据此报告动态预算提高了成功率。']
    write(out/'SUMMARY.json',dict(status=status,evidence=summary))
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    write(out/'COMPLETE.json',dict(status=status,manifest_sha256=sha(ROOT/'MANIFEST.json'),
        evidence=receipts,files={str(out/n):sha(out/n) for n in ('SUMMARY.json','REPORT_ZH.md')}))

if __name__=='__main__':main()
