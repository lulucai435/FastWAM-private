"""Fixed equal-dose V-intervention comparisons; CPU only, no rule fitting.

One target is compared with the same three random regions from the preceding
experiment. The primary contrast requires valid matching for all four regions
in both budget layers. Invalid-dose responses are retained but not pooled into
the matched result. No proprio, complete suffix action or GPU is used.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'rescue_signal_intervention_probe_20261113_v1/results/INTERVENTION_RESULTS.json'
VARIANTS=('attention_target','attention_random0','attention_random1','attention_random2',
          'novelty_target','novelty_random0','novelty_random1','novelty_random2','fixed_attention')
BUDGETS=(97,165)
EPS=1e-12


def read(path):
    return json.loads(Path(path).read_text())


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a,float)**2)))


def tensor(f,key,shape):
    a=np.asarray(f[key],float)
    if a.size!=int(np.prod(shape)) or a.shape[-2:]!=(8,14):raise ValueError((key,a.shape,shape))
    if not np.isfinite(a).all():raise ValueError((key,'nonfinite'))
    return a.reshape(shape)


def metrics(e97,e165,d):
    interaction=e165-e97;energy=float(np.sum(d*d))
    out=dict(response97_rms=rms(e97),response165_rms=rms(e165),interaction_rms=rms(interaction),
             original_budget_delta_rms=rms(d),
             lost_delta_component=float(-np.sum(interaction*d)/energy) if energy>EPS else None,
             along_original_budget_delta=float(np.sum(interaction*d)/((np.linalg.norm(d)+EPS)*np.sqrt(d.size))),
             interaction_first2_rms=rms(interaction[:2]),interaction_last6_rms=rms(interaction[2:]))
    for side,col in [('left',6),('right',13)]:
        for half,sl in [('first2',slice(0,2)),('last6',slice(2,8))]:
            out[f'interaction_{side}_grip_{half}_signed']=float(interaction[sl,col].mean())
    return out


def mean_metrics(rows):
    return {key:float(np.mean([r[key] for r in rows])) if all(r[key] is not None for r in rows) else None for key in rows[0]}


def difference(a,b):
    return {key:float(value-b[key]) if value is not None and b[key] is not None else None for key,value in a.items()}


def relation(a,b):
    if a is None or b is None:return 'undefined'
    if a==0 or b==0:return 'contains_exact_zero'
    return 'same_sign' if a*b>0 else 'opposite_sign'


def analyze_state(label,folder,previous_states,previous_comparisons):
    meta=read(folder/'METADATA.json')
    if tuple(meta['variant_names'])!=VARIANTS:raise ValueError('Unexpected variant order')
    with np.load(folder/'FEATURES.npz',allow_pickle=False) as saved:f={k:saved[k].copy() for k in saved}
    doses=np.asarray(f['dose_fractions'],float).reshape(-1)
    if not np.array_equal(doses,np.array([.5,1.])):raise ValueError(('Unexpected fixed doses',doses))
    nd,nv=len(doses),len(VARIANTS)
    valid=np.asarray(f['variant_valid'],bool).reshape(nv)
    match=np.asarray(f['dose_match_valid'],bool).reshape(nd,nv,2)
    requested=np.asarray(f['requested_l2_by_dose_budget'],float).reshape(nd,2)
    actual=np.asarray(f['actual_v_change_l2'],float).reshape(nd,nv,2)
    actual_rms=np.asarray(f['actual_v_change_rms'],float).reshape(nd,nv,2)
    alpha=np.asarray(f['alpha'],float).reshape(nd,nv,2)
    saved_error=np.asarray(f['dose_relative_error'],float).reshape(nd,nv,2)
    original_norm=np.asarray(f['original_v_change_l2_by_budget'],float).reshape(nv,2)
    base97=tensor(f,'baseline_clean97_tokens',(8,14));base165=tensor(f,'baseline_clean165_tokens',(8,14));d=base165-base97
    clean97=tensor(f,'intervention_clean97_tokens',(nd,nv,8,14));clean165=tensor(f,'intervention_clean165_tokens',(nd,nv,8,14))
    e97=clean97-base97;e165=clean165-base165
    indices=np.asarray(f['region_indices']).reshape(nv,-1)
    views=np.asarray(f['region_view']).reshape(nv);boxes=np.asarray(f['region_boxes']).reshape(nv,4)
    unique=np.asarray(f['region_unique_id']).reshape(nv)
    basic={k:label[k] for k in ['state_id','task','scene','group','index','delta_sr']}
    old=previous_states[label['state_id']]
    old_by_variant={r['variant']:r for r in old['responses']}
    previous_d=old['original_budget_delta_rms']
    responses=[];by_dose={};dose_cells=[]
    for di,dose in enumerate(doses):
        by_dose[float(dose)]={}
        for vi,name in enumerate(VARIANTS):
            if not valid[vi]:continue
            region_indices=[int(i) for i in indices[vi] if i>=0]
            old_region=old_by_variant.get(name)
            if old_region is None or region_indices!=old_region['indices'] or int(views[vi])!=old_region['view_id']:
                raise ValueError((label['state_id'],name,'region differs from previous fixed-region experiment'))
            cells=[]
            for bi,budget in enumerate(BUDGETS):
                req=float(requested[di,bi]);act=float(actual[di,vi,bi]);err=act-req
                relative=abs(err)/req if req>0 else None
                cell=dict(**basic,dose_fraction=float(dose),variant=name,budget=budget,unique_id=int(unique[vi]),
                          requested_l2=req,actual_l2=act,actual_rms=float(actual_rms[di,vi,bi]),
                          original_unscaled_l2=float(original_norm[vi,bi]),alpha=float(alpha[di,vi,bi]),
                          signed_l2_error=float(err),absolute_l2_error=float(abs(err)),relative_l2_error=relative,
                          probe_relative_l2_error=float(saved_error[di,vi,bi]),dose_match_valid=bool(match[di,vi,bi] and req>0))
                if not all(np.isfinite(v) for v in [req,act,cell['actual_rms'],cell['alpha'],cell['probe_relative_l2_error']]):
                    raise ValueError((label['state_id'],name,'nonfinite dose diagnostic'))
                cells.append(cell);dose_cells.append(cell)
            row=dict(**basic,dose_fraction=float(dose),variant=name,indices=region_indices,view_id=int(views[vi]),
                     box=[int(x) for x in boxes[vi]],unique_id=int(unique[vi]),
                     both_budgets_matched=all(c['dose_match_valid'] for c in cells),dose_diagnostics=cells,
                     metrics=metrics(e97[di,vi],e165[di,vi],d))
            responses.append(row);by_dose[float(dose)][name]=row
    comparisons=[]
    for di,dose in enumerate(doses):
        current=by_dose[float(dose)]
        for family in ['attention','novelty']:
            names=[family+'_target']+[family+f'_random{i}' for i in range(3)]
            available=all(name in current for name in names)
            row=dict(**basic,dose_fraction=float(dose),target_family=family,original_budget_delta_rms=rms(d),
                     previous_original_budget_delta_rms=previous_d,baseline_delta_rms_change=rms(d)-previous_d,
                     all_four_regions_available=available,primary_match_valid=False)
            previous=previous_comparisons[(label['state_id'],family)]
            row['previous_unmatched_contrast']=previous['target_minus_random_mean_metrics']
            if not available:
                row.update(primary_contrast=None,invalid_variants=[name for name in names if name not in current]);comparisons.append(row);continue
            target=current[names[0]];random=[current[name] for name in names[1:]]
            if not all(r['view_id']==target['view_id'] and len(r['indices'])==len(target['indices']) for r in random):
                raise ValueError((label['state_id'],family,'same-view/same-area controls required'))
            random_mean=mean_metrics([r['metrics'] for r in random])
            observed=difference(target['metrics'],random_mean)
            accepted=all(current[name]['both_budgets_matched'] for name in names)
            primary=observed if accepted else None
            row.update(target=target,random=random,random_unique_regions=len({tuple(r['indices']) for r in random}),
                       all_random_mean_metrics=random_mean,observed_unqualified_contrast=observed,
                       primary_match_valid=accepted,primary_contrast=primary,
                       invalid_variants=[name for name in names if not current[name]['both_budgets_matched']],
                       matched_random_count=sum(r['both_budgets_matched'] for r in random),
                       target_interaction_exceeds_all_random=bool(target['metrics']['interaction_rms']>max(r['metrics']['interaction_rms'] for r in random)) if accepted else None,
                       fixed_direction_relation_to_previous=relation(primary['lost_delta_component'] if primary else None,previous['target_minus_random_mean_metrics']['lost_delta_component']))
            if accepted:
                old_lost=previous['target_minus_random_mean_metrics']['lost_delta_component']
                row['lost_component_change_from_previous']=float(primary['lost_delta_component']-old_lost) if primary['lost_delta_component'] is not None and old_lost is not None else None
            if 'fixed_attention' in current:
                fixed=current['fixed_attention'];fixed_valid=target['both_budgets_matched'] and fixed['both_budgets_matched']
                row.update(fixed_attention_same_view=target['view_id']==fixed['view_id'],fixed_attention_match_valid=fixed_valid,
                           target_minus_fixed_contrast=difference(target['metrics'],fixed['metrics']) if fixed_valid else None)
            comparisons.append(row)
    return dict(**basic,metadata=meta,original_budget_delta_rms=rms(d),responses=responses,comparisons=comparisons,dose_cells=dose_cells,
                invalid_region_variants=[name for vi,name in enumerate(VARIANTS) if not valid[vi]])


def dose_summary(states):
    cells=[c for s in states for c in s['dose_cells']];out=[]
    for dose in [.5,1.]:
        for budget in BUDGETS:
            cc=[c for c in cells if c['dose_fraction']==dose and c['budget']==budget]
            unique={(c['state_id'],c['unique_id']):c for c in cc};errors=[c['relative_l2_error'] for c in cc if c['relative_l2_error'] is not None]
            out.append(dict(dose_fraction=dose,budget=budget,variant_slots=len(cc),matched_variant_slots=sum(c['dose_match_valid'] for c in cc),
                            unique_region_slots=len(unique),matched_unique_region_slots=sum(c['dose_match_valid'] for c in unique.values()),
                            match_rate=float(np.mean([c['dose_match_valid'] for c in cc])) if cc else None,
                            median_relative_error=float(np.median(errors)) if errors else None,max_relative_error=float(max(errors)) if errors else None,
                            max_absolute_l2_error=float(max(c['absolute_l2_error'] for c in cc)) if cc else None,
                            requested_l2_min=float(min(c['requested_l2'] for c in cc)) if cc else None,
                            requested_l2_max=float(max(c['requested_l2'] for c in cc)) if cc else None))
    return out


def outcome_summary(comparisons):
    out=[]
    for family in ['attention','novelty']:
        for dose in [.5,1.]:
            for target in [1,0,-1]:
                all_rows=[r for r in comparisons if r['target_family']==family and r['dose_fraction']==dose and r['delta_sr']==target]
                rr=[r for r in all_rows if r['primary_match_valid']]
                values=[r['primary_contrast']['lost_delta_component'] for r in rr if r['primary_contrast']['lost_delta_component'] is not None]
                out.append(dict(target_family=family,dose_fraction=dose,delta_sr=target,available_states=len(all_rows),matched_states=len(rr),
                                lost_component_median=float(np.median(values)) if values else None,lost_component_values=values,
                                same_direction_as_previous=sum(r['fixed_direction_relation_to_previous']=='same_sign' for r in rr),
                                opposite_direction_to_previous=sum(r['fixed_direction_relation_to_previous']=='opposite_sign' for r in rr),
                                target_interaction_exceeds_all_random=sum(r['target_interaction_exceeds_all_random'] for r in rr)))
    return out


def report(result):
    fmt=lambda x:'NA' if x is None else f'{x:.4g}'
    lines=['# 固定区域、等V扰动剂量：早期预算交互','',
           f"沿用前轮{len(result['states'])}个开发状态与固定区域；剂量0.5/1.0，没有新SR、完整后缀、拟合或阈值搜索。",
           '同一状态、同一预算层内，各区域使用相同请求V扰动L2；97层7与165层29各自匹配，不是跨层相同干预。bf16实际误差和probe预先定义的有效标记均保留。',
           '固定方向：D=未干预clean165−clean97，I=(干预165−基准165)−(干预97−基准97)，lost=−<I,D>/||D||²。正值仅表示沿原D方向的分量下降，不表示总范数下降或165收益提高。',
           '主比较严格要求target和原先3个随机区域在两个预算层均有效；不以删掉失配随机来改善主结果。失配原始响应另外保留。不同剂量、随机区域与重复位置都不是新增环境样本。','',
           '|剂量|预算层|匹配variant槽/总数|匹配不同区域槽/总数|相对误差中位/最大|最大L2绝对误差|','|---:|---:|---|---|---|---:|']
    for r in result['dose_summary']:
        lines.append(f"|{r['dose_fraction']}|{r['budget']}|{r['matched_variant_slots']}/{r['variant_slots']}|{r['matched_unique_region_slots']}/{r['unique_region_slots']}|{fmt(r['median_relative_error'])}/{fmt(r['max_relative_error'])}|{fmt(r['max_absolute_l2_error'])}|")
    lines+=['','## 固定方向的target−3随机均值','',
            '前轮数值为未匹配剂量对照，不当作新标签。baseline D RMS显式展示，避免把分母变化当作视觉作用。','',
            '|目标/状态|标签|baseline D RMS|前轮lost差|0.5剂量lost差|1.0剂量lost差|有效0.5/1.0|','|---|---:|---:|---:|---:|---:|---|']
    by_key={(r['state_id'],r['target_family'],r['dose_fraction']):r for r in result['comparisons']}
    for family in ['attention','novelty']:
        for state in result['states']:
            a,b=[by_key[(state['state_id'],family,dose)] for dose in [.5,1.]]
            value=lambda r:r['primary_contrast']['lost_delta_component'] if r['primary_match_valid'] else None
            name=f"{family}/{state['task']}/{state['scene']}/p{state['index']}"
            lines.append(f"|{name}|{state['delta_sr']:+d}|{fmt(state['original_budget_delta_rms'])}|{fmt(a['previous_unmatched_contrast']['lost_delta_component'])}|{fmt(value(a))}|{fmt(value(b))}|{a['primary_match_valid']}/{b['primary_match_valid']}|")
    lines+=['','## 有效匹配状态的标签分组（仅描述）','',
            '|目标|剂量|原标签|有效/已有状态|lost差中位|同前轮方向/反向|I大于全部随机的状态数|','|---|---:|---:|---|---:|---|---:|']
    for r in result['outcome_summary']:
        lines.append(f"|{r['target_family']}|{r['dose_fraction']}|{r['delta_sr']:+d}|{r['matched_states']}/{r['available_states']}|{fmt(r['lost_component_median'])}|{r['same_direction_as_previous']}/{r['opposite_direction_to_previous']}|{r['target_interaction_exceeds_all_random']}|")
    lines+=['','## 同阶段与高分害例的局部方向','',
            '|目标/状态/剂量|前2/后6 I RMS差|前2左/右夹爪有符号差|后6左/右夹爪有符号差|','|---|---|---|---|']
    for r in result['comparisons']:
        selected=(r['task']=='handover_block' and r['index']==1) or (r['task']=='hanging_mug' and ((r['scene'] in [8,9] and r['index']==6) or (r['scene']==3 and r['index'] in [10,21,32])))
        if not selected or not r['primary_match_valid']:continue
        c=r['primary_contrast'];name=f"{r['target_family']}/{r['task']}/{r['scene']}/p{r['index']}/{r['dose_fraction']}"
        lines.append('|'+name+'|'+f"{fmt(c['interaction_first2_rms'])}/{fmt(c['interaction_last6_rms'])}|"+
                     f"{fmt(c['interaction_left_grip_first2_signed'])}/{fmt(c['interaction_right_grip_first2_signed'])}|"+
                     f"{fmt(c['interaction_left_grip_last6_signed'])}/{fmt(c['interaction_right_grip_last6_signed'])}|")
    lines+=['','等幅后方向保留，最多支持这些固定区域的内容方向/位置效应没有被总V扰动L2完全解释；仍未匹配所有注意力分布或层位置，也未证明完整动作后果或救回收益。若方向翻转或显著减弱，应保留失败，不能重选区域/符号来救回结果。',
            '固定平均attention区域只作位置对照；跨view及全状态平均图的transductive性质不允许将其叫作独立在线信号。所有原始响应、剂量无效项和固定图对照保留于JSON/CSV。','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--previous-results',type=Path,default=PREVIOUS);args=p.parse_args()
    previous=read(args.previous_results)
    old_states={r['state_id']:r for r in previous['states']};old_comparisons={(r['state_id'],r['target_family']):r for r in previous['comparisons']}
    labels=read(args.root/'LABELS.json')['rows'];states=[analyze_state(r,args.root/'features'/r['state_id'],old_states,old_comparisons) for r in labels]
    comparisons=[r for s in states for r in s['comparisons']]
    result=dict(states=states,comparisons=comparisons,dose_summary=dose_summary(states),outcome_summary=outcome_summary(comparisons),
                previous_results=str(args.previous_results),primary_policy='All target plus three original random regions must be dose-match valid in both budgets',
                caveat='Same outcome-selected development states. Fixed signs and regions; no threshold fitting, independent validation, new rollout, full suffix or deployment benefit claim.')
    out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    (out/'EQUAL_DOSE_RESULTS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    flat=[]
    for s in states:
        for r in s['responses']:
            row={k:r[k] for k in ['state_id','task','scene','group','index','delta_sr','dose_fraction','variant','view_id','unique_id','both_budgets_matched']}
            row.update(region_indices=json.dumps(r['indices']),**r['metrics'])
            for c in r['dose_diagnostics']:
                for k in ['requested_l2','actual_l2','actual_rms','alpha','signed_l2_error','relative_l2_error','dose_match_valid']:
                    row[f'{k}_{c["budget"]}']=c[k]
            flat.append(row)
    with (out/'equal_dose_responses.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    (out/'REPORT_ZH.md').write_text(report(result))
    complete=dict(states=len(states),variant_dose_rows=len(flat),target_dose_comparisons=len(comparisons),
                  valid_primary_comparisons=sum(r['primary_match_valid'] for r in comparisons))
    (out/'COMPLETE.json').write_text(json.dumps(complete,indent=2)+'\n');print(json.dumps(complete,indent=2))


if __name__=='__main__':main()
