"""Read-only phase-stratified analysis of existing calibration and action-error data."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
AUD=ROOT.parent
BASE=AUD/'action_residual_acs_20261019_v1'
FEATURE=BASE/'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/features/calibration'
FRONT=AUD/'corrected_budget_frontier_20261108_v1'
RUN=AUD/'terminal97_prefix_ablation_20261121_v1/attempts/local_01'
PHASES=['early','middle','late']
pins={}
def read(p):
 p=Path(p);pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def array(p):
 p=Path(p);pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return np.load(p,allow_pickle=False)
def write(name,d): (ROOT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(name,rows):
 with (ROOT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score(s,m):
 a=np.zeros(30,dtype=int);terms=[]
 for t in range(10):
  a[~m[t]]=t
  terms.append(s[np.arange(30),a,t])
 return float(np.sum(terms))
bank=read(FRONT/'SCHEDULES.json')['arms']
masks={n:np.asarray(next(r['mask'] for r in bank if r['name']==n),bool) for n in ['terminal_plain_b97','global50']}
new=read(AUD/'terminal97_prefix_ablation_20261121_v1/SCHEDULES.json')
masks['terminal97_no_prefix']=np.asarray(next(r['mask'] for r in new['arms'] if r['name']=='terminal97_no_prefix'),bool)
records=[r for r in read(BASE/'INPUTS.json')['states'] if r['episode_rank']==0]
assert len(records)==36
stored=array(AUD/'global_dynamic_cache_20261025_v1/similarity.npy')
all_sims=[]; phase_sims={p:[] for p in PHASES};rows=[]
manifest=read(AUD/'global_dynamic_cache_20261025_v1/MANIFEST.json')['files']
for r in records:
 p=FEATURE/f"state_{r['id']:03d}"/'similarities.npz'
 z=array(p);assert pins[str(p)]==manifest[str(p)]
 s=z['cosine'].astype(np.float64);all_sims.append(s);phase_sims[r['rollout_phase']].append(s)
 row=dict(id=r['id'],task_index=r['task_index'],episode_index=r['episode_index'],phase=r['rollout_phase'],frame_fraction=r['frame_fraction'])
 for n,m in masks.items(): row[n+'_score']=score(s,m);row[n+'_deficit']=300-score(s,m)
 row['gain_97_to165']=row['global50_score']-row['terminal_plain_b97_score']
 rows.append(row)
assert np.array_equal(np.mean(all_sims,axis=0,dtype=np.float64),stored)
means={p:np.mean(phase_sims[p],axis=0,dtype=np.float64) for p in PHASES}
np.savez_compressed(ROOT/'PHASE_SIMILARITY.npz',**means)
summary={}
for p in PHASES:
 rr=[r for r in rows if r['phase']==p];assert len(rr)==12
 summary[p]={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k.endswith(('_score','_deficit')) or k=='gain_97_to165'}
 summary[p]['states']=12
 summary[p]['offdiagonal_cosine_mean']=float(means[p][:,np.triu_indices(10,1)[0],np.triu_indices(10,1)[1]].mean())
 for n,m in masks.items():assert abs(score(means[p],m)-summary[p][n+'_score'])<1e-10
paired=[]
for task in range(12):
 rr={r['phase']:r for r in rows if r['task_index']==task}
 paired.append(dict(task_index=task,**{p:rr[p]['gain_97_to165'] for p in PHASES},lowest_gain_phase=min(PHASES,key=lambda p:rr[p]['gain_97_to165']),lowest97deficit_phase=min(PHASES,key=lambda p:rr[p]['terminal_plain_b97_deficit'])))
cohort=read(FRONT/'COHORT.json')['states']; action=[]
assert (RUN/'COMPLETE.json').exists()
for r in cohort:
 d=read(RUN/'batches/batch_000/states'/f"state_{r['id']:05d}"/'metrics.json')
 assert d['state']['observation_sha256']==r['observation_sha256']
 frac=r['phase_fraction'][0]/r['phase_fraction'][1]
 p={.25:'early',.5:'middle',.75:'late'}[frac]
 q={x['arm']:x['errors']['rmse8'] for x in d['rows']}
 action.append(dict(state_id=r['state_id'],task=r['task_name'],phase=p,phase_fraction=frac,rmse97=q['terminal_plain_b97'],rmse165=q['global50'],rmse97_no_prefix=q['terminal97_no_prefix'],improvement=q['terminal_plain_b97']-q['global50']))
acts={p:dict(states=sum(r['phase']==p for r in action),**{k:float(np.mean([r[k] for r in action if r['phase']==p])) for k in ['rmse97','rmse165','rmse97_no_prefix','improvement']}) for p in PHASES}
action_paired=[]
for task in sorted({r['task'] for r in action}):
 rr={r['phase']:r for r in action if r['task']==task}
 action_paired.append(dict(task=task,**{p:rr[p]['improvement'] for p in PHASES},lowest_gain_phase=min(PHASES,key=lambda p:rr[p]['improvement'])))
result=dict(calibration=summary,calibration_task_pairs=paired,action_error=acts,action_task_pairs=action_paired,
 calibration_middle_lowest_gain=sum(r['lowest_gain_phase']=='middle' for r in paired),calibration_middle_lowest97deficit=sum(r['lowest97deficit_phase']=='middle' for r in paired),action_middle_lowest_gain=sum(r['lowest_gain_phase']=='middle' for r in action_paired),
 limitations=['Calibration is12tasks x1episode x3states at approx10/50/85percent. Mean table defines same calibration proxy used to optimize existing schedules.', 'Actual error uses a different exposed24state cohort8tasks at25/50/75percent; same-phase summaries are not paired statewise score/error correlation.', 'Noise differs across sampled states; phase effects are not isolated causal effects.','No new GPU rollout, no online gating/SR claim. Phase fraction requires trajectory length and is not an available online oracle.'])
write('RESULTS.json',result);csvwrite('CALIBRATION_STATES.csv',rows);csvwrite('CALIBRATION_TASK_PAIRS.csv',paired);csvwrite('ACTION_ERRORS.csv',action);csvwrite('ACTION_TASK_PAIRS.csv',action_paired)
write('PROVENANCE.json',dict(files=pins,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
lines=['# 按早、中、晚保留状态差异的相似度诊断','','固定现有97/165调度，未重新优化mask；只读取已有数据，无新增GPU推理。', '', '36校准状态拆成3组，每组12任务各1个状态；分别输出3×30×10×10的均值表。完整平均与原共享表逐元素完全一致。', '', 'score=各层各步相对最近刷新锚点的余弦相似度之和，满分300；deficit=300-score，越小越好。增益=score165-score97，保留负值，因为两张表并非嵌套。','','|位置|97 score|165 score|97 deficit|165 deficit|升级增益|','|---|---:|---:|---:|---:|---:|']
for p,v in summary.items():lines.append(f"|{p}|{v['terminal_plain_b97_score']:.6f}|{v['global50_score']:.6f}|{v['terminal_plain_b97_deficit']:.6f}|{v['global50_deficit']:.6f}|{v['gain_97_to165']:.6f}|")
lines+=['',f"12任务内逐一比较：中间位置升级增益最小的任务数为{result['calibration_middle_lowest_gain']}/12；中间位置97 deficit最小为{result['calibration_middle_lowest97deficit']}/12。",'', '另一个24状态开发队列上的真实前8动作RMSE（同backend Full300参考）：','','|位置|状态数|97 RMSE|165 RMSE|升级带来的RMSE下降|','|---|---:|---:|---:|---:|']
for p,v in acts.items():lines.append(f"|{p}|{v['states']}|{v['rmse97']:.6f}|{v['rmse165']:.6f}|{v['improvement']:.6f}|")
lines+=['',f"8个任务内逐一比较：中间位置RMSE改善最小为{result['action_middle_lowest_gain']}/8。",'', '两组数据不是相同状态：校准采样约10%/50%/85%，动作误差队列采样25%/50%/75%，不能把两张汇总表当成逐状态相关性证据。每任务仅一条轨迹，且状态间噪声种子不同；只能描述当前样本的阶段差异。', '', '后续判断应检查任务内一致性与相同状态上的score—动作误差对应；相似度不等同SR，位置分组不等同语义技能或在线可识别阶段。', '', '[逐状态校准得分](CALIBRATION_STATES.csv) · [任务内对照](CALIBRATION_TASK_PAIRS.csv) · [已有动作误差](ACTION_ERRORS.csv) · [全部数据](RESULTS.json)']
late_max=sum(max(PHASES,key=lambda p:r[p])=='late' for r in action_paired)
without_mug={p:float(np.mean([r['improvement'] for r in action if r['phase']==p and r['task']!='hanging_mug'])) for p in PHASES}
lines += ['', '## 解释', '', '当前校准表不支持中期普遍更容易复用：中期97得分略低、升级得分增益略高。', f'动作误差的晚期平均收益主要受挂杯影响：8任务只有{late_max}个在晚期收益最大。移除挂杯仅作敏感性诊断，早/中/晚平均RMSE改善分别为{without_mug["early"]:.6f}/{without_mug["middle"]:.6f}/{without_mug["late"]:.6f}，阶段排序会改变；全部任务仍是主分析。', '例子：交接积木在早期收益最大；按尺寸排积木和开笔记本在中期最大；挂杯在晚期最大。应继续研究具体状态/任务内的交互差异，不能由当前数据制定统一的中期低预算或晚期高预算规则。']
(ROOT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
print((ROOT/'REPORT_ZH.md').read_text())
