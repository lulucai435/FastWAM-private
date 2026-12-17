"""Describe paired interventions without counting correlated branch points as new scenes."""
from common import ROOT,protocol,cohort,load_episode,read,write,sha
from pathlib import Path

def compare_continuations(new,old):
    key=lambda r:(r['task'],r['scene_id'],r['branch_plan'])
    original={key(r):r for r in old};assert len(original)==len(old)
    assert len({key(r) for r in new})==len(new) and set(original)=={key(r) for r in new}
    rows=[]
    for r in new:
        o=original[key(r)];assert r['rmse_gain']==o['rmse_gain']
        rows.append(dict(task=r['task'],scene_id=r['scene_id'],branch_plan=r['branch_plan'],
            delta_success_continue165=o['high_minus_low_success'],delta_success_continue97=r['high_minus_low_success'],
            delta_success_shift=r['high_minus_low_success']-o['high_minus_low_success']))
    return rows

def main():
    pairs=[];pins={}
    for task,cases in cohort()['cases'].items():
        for c in cases:
            h=load_episode(task,'current165_then97',c['case_id']);l=load_episode(task,'current97_then97',c['case_id']);assert h and l
            hf=read(h['fork_path']);lf=read(l['fork_path'])
            assert hf['branch_snapshot_sha256']==lf['branch_snapshot_sha256']
            pairs.append(dict(continuation_budget=97,task=task,scene_id=c['scene_id'],case_id=c['case_id'],stratum=c['stratum'],branch_plan=c['plan_index'],
                rmse_gain=c['gain'],high_success=h['success'],low_success=l['success'],
                high_minus_low_success=int(h['success'])-int(l['success']),high_steps=h['steps'],low_steps=l['steps'],
                high_final_progress=hf['final_progress'],low_final_progress=lf['final_progress'],
                high_after_chunk_progress=hf.get('after_chunk_progress',hf['final_progress']),
                low_after_chunk_progress=lf.get('after_chunk_progress',lf['final_progress']),
                action_difference_rmse8=lf['action_difference_rmse8'],branch_state_exact=True))
            for e in (h,l):
                for path in (e['fork_path'],e['video_path']):pins[path]=sha(path)
    strata={}
    for label in ('max_rmse_gain','small_abs_rmse_gain'):
        rows=[x for x in pairs if x['stratum']==label]
        strata[label]=dict(pairs=len(rows),high_only_success=sum(x['high_minus_low_success']==1 for x in rows),
            low_only_success=sum(x['high_minus_low_success']==-1 for x in rows),both_success=sum(x['high_success'] and x['low_success'] for x in rows),
            both_failure=sum(not x['high_success'] and not x['low_success'] for x in rows))
    discordant=sum(x['high_minus_low_success']!=0 for x in pairs)
    old=read(Path(protocol()['paired_continuation165_root'])/'results/RESULTS.json')['pairs']
    comparison=compare_continuations(pairs,old)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    write(out/'RESULTS.json',dict(pairs=pairs,strata=strata,discordant_pairs=discordant,source_episodes=6,continuation_comparison=comparison,continuation_budget=97,
        causal_scope='Exactly one plan budget differs, at an exactly matched replay state. Subsequent observations may diverge; subsequent policy always97. Prefix states are visited by165, not a97 on-policy distribution.',
        limitations=['Development data and label-selected points; not a new policy SR evaluation.',
                    'Twelve branch pairs arise from six source trajectories and are not twelve independent scenes.',
                    'No success change in this small experiment would be inconclusive, not proof that budget never matters.']))
    lines=['# 单 plan 预算的控制价值：后续固定97','',f'完成24次rollout，12个配对干预点，来自6条开发轨迹。成功结果不同的干预点：{discordant}/12。','',
        '分叉前输入及动作必须复现原teacher；两臂分叉处物理状态严格匹配。两臂在分叉前使用165，当前plan分别使用165和97，此后两臂都固定97。',
        '干预点按已有RMSE标签选取，属于机制探索；两个点来自同一轨迹，不能当成独立场景扩充样本量。','',
        '| 任务 | 场景 | 点类型 | plan | RMSE增益 | 165成功 | 97成功 | 165步数 | 97步数 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in pairs:lines.append(f"| {x['task']} | {x['scene_id']} | {x['stratum']} | {x['branch_plan']} | {x['rmse_gain']:.6f} | {int(x['high_success'])} | {int(x['low_success'])} | {x['high_steps']} | {x['low_steps']} |")
    lines+=['','完整的接触状态、目标距离和分叉后首个动作块指标见RESULTS.json。诊断额外运行97/165/300分支，其耗时不作为部署速度。']
    lines+=['','## 后续策略对控制标签的影响','','| 任务 | 场景 | plan | 后续165的成功差 | 后续97的成功差 |','|---|---:|---:|---:|---:|']
    for x in comparison:lines.append(f"| {x['task']} | {x['scene_id']} | {x['branch_plan']} | {x['delta_success_continue165']} | {x['delta_success_continue97']} |")
    lines+=['','成功差 = 当前165成功标志 − 当前97成功标志。两种后续策略都从原165轨迹的同一状态出发；不能声称代表97策略实际访问的全部状态。本轮不训练或部署预算预测器。']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    write(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),files={str(out/n):sha(out/n) for n in ('RESULTS.json','REPORT_ZH.md')},evidence=pins))

if __name__=='__main__':main()
