"""Fixed, CPU-only within-state analysis of local V-content interventions.

No predictor/threshold search, suffix outputs, rollout execution or proprio
subtraction. Region repeats are controls within one state, not independent data.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EXPECTED_VARIANTS = ('attention_target', 'attention_random0', 'attention_random1', 'attention_random2',
                     'novelty_target', 'novelty_random0', 'novelty_random1', 'novelty_random2', 'fixed_attention')
ARMS = list(range(6)) + list(range(7, 13))
GRIPS = [6, 13]
EPS = 1e-12
VIEWS = {0:'head', 1:'left', 2:'right'}


def read(path):
    return json.loads(Path(path).read_text())


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float)**2)))


def cosine(a, b):
    return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+EPS))


def projection(a, b):
    return float(np.sum(a*b)/((np.linalg.norm(b)+EPS)*np.sqrt(a.size)))


def tensor(f, key, n=None):
    a=np.asarray(f[key],float)
    expected=8*14*(1 if n is None else n)
    if a.size!=expected or a.shape[-2:]!=(8,14):raise ValueError((key,a.shape,'unexpected action tensor shape'))
    if not np.isfinite(a).all():raise ValueError((key,'nonfinite values'))
    return a.reshape((8,14) if n is None else (n,8,14))


def response_metrics(e97, e165, baseline_delta):
    """I=(intervened165-base165)-(intervened97-base97); sign never fitted."""
    interaction=e165-e97
    common=(e165+e97)/2
    original_energy=float(np.sum(baseline_delta**2))
    result=dict(response97_rms=rms(e97),response165_rms=rms(e165),common_response_rms=rms(common),
                interaction_rms=rms(interaction),interaction_arm_rms=rms(interaction[:,ARMS]),
                interaction_grip_rms=rms(interaction[:,GRIPS]),
                interaction_first2_rms=rms(interaction[:2]),interaction_last6_rms=rms(interaction[2:]),
                interaction_cos_original_budget_delta=cosine(interaction,baseline_delta),
                interaction_along_original_budget_delta=projection(interaction,baseline_delta),
                # Positive enlarges the original budget gap's parallel component;
                # negative attenuates it. Zero-budget-gap cases are undefined.
                parallel_budget_gap_fraction=float(np.sum(interaction*baseline_delta)/original_energy) if original_energy>EPS else None,
                lost_delta_component=float(-np.sum(interaction*baseline_delta)/original_energy) if original_energy>EPS else None,
                response97_response165_cos=cosine(e97,e165),
                budget_specific_fraction=float(np.linalg.norm(interaction)/(np.linalg.norm(e97)+np.linalg.norm(e165)+EPS)),
                original_budget_delta_rms=rms(baseline_delta))
    for side,col in [('left',6),('right',13)]:
        for part,sl in [('first2',slice(0,2)),('last6',slice(2,8))]:
            result[f'interaction_{side}_grip_{part}_signed']=float(interaction[sl,col].mean())
    return result


def region_similarity(a, b):
    aa,bb=set(a['indices']),set(b['indices'])
    return dict(same_view=a['view_id']==b['view_id'],same_area=len(aa)==len(bb),
                overlap_tokens=len(aa&bb),jaccard=float(len(aa&bb)/len(aa|bb)),
                identical_region=aa==bb,same_unique_id=a['unique_id']==b['unique_id'])


def subtract_metrics(a, b):
    return {k:float(v-b[k]) if v is not None and b[k] is not None else None for k,v in a.items()}


def mean_metrics(records):
    result={}
    for k in records[0]:
        values=[r[k] for r in records if r[k] is not None]
        result[k]=float(np.mean(values)) if values else None
    return result


def analyze_state(label, folder):
    meta=read(folder/'METADATA.json')
    variant_names=tuple(meta['variant_names'])
    if variant_names!=EXPECTED_VARIANTS:raise ValueError(('Unexpected variant order',variant_names))
    with np.load(folder/'FEATURES.npz',allow_pickle=False) as saved:f={k:saved[k].copy() for k in saved}
    n=len(variant_names)
    base97=tensor(f,'baseline_clean97_tokens');base165=tensor(f,'baseline_clean165_tokens')
    baseline_delta=base165-base97
    c97=tensor(f,'intervention_clean97_tokens',n);c165=tensor(f,'intervention_clean165_tokens',n)
    valid=np.asarray(f['variant_valid']).astype(bool).reshape(n)
    e97=c97-base97;e165=c165-base165
    # Algebra checks only; collector provenance/manifests are not re-audited.
    for key,expected in [('response97_tokens',e97),('response165_tokens',e165),('budget_delta_change_tokens',e165-e97)]:
        if key in f and not np.allclose(tensor(f,key,n)[valid],expected[valid],rtol=1e-5,atol=2e-6):
            raise ValueError((label['state_id'],key,'does not match saved early clean outputs'))
    if 'baseline_budget_delta_tokens' in f and not np.allclose(tensor(f,'baseline_budget_delta_tokens'),baseline_delta,rtol=1e-5,atol=2e-6):
        raise ValueError((label['state_id'],'baseline budget delta mismatch'))
    indices=np.asarray(f['region_indices']).reshape(n,-1)
    views=np.asarray(f['region_view']).reshape(n);boxes=np.asarray(f['region_boxes']).reshape(n,4)
    unique=np.asarray(f['region_unique_id']).reshape(n)
    v_rms=np.asarray(f['world_v_change_rms_by_budget'],float).reshape(n,2)
    v_norm=np.asarray(f['world_v_change_norm_by_budget'],float).reshape(n,2)
    attention_mass=np.asarray(f['region_attention_mass'],float).reshape(n)
    basic={k:label[k] for k in ['state_id','task','scene','group','index','delta_sr']}
    regions={};responses=[];raw={}
    for j,name in enumerate(variant_names):
        if not valid[j]:continue
        ix=[int(x) for x in indices[j] if x>=0]
        if len(ix)!=4 or len(set(ix))!=4:raise ValueError((label['state_id'],name,'expected four unique region tokens'))
        region=dict(variant=name,view_id=int(views[j]),view=VIEWS.get(int(views[j]),'unknown'),indices=ix,
                    box=[int(x) for x in boxes[j]],unique_id=int(unique[j]))
        regions[name]=region
        metrics=response_metrics(e97[j],e165[j],baseline_delta)
        quality=dict(v_change_rms97=float(v_rms[j,0]),v_change_rms165=float(v_rms[j,1]),
                     v_change_norm97=float(v_norm[j,0]),v_change_norm165=float(v_norm[j,1]),
                     selection_layer2_attention_mass=float(attention_mass[j]))
        if not all(np.isfinite(list(quality.values()))):raise ValueError((label['state_id'],name,'nonfinite intervention quality'))
        responses.append(dict(**basic,**region,metrics=metrics,quality=quality))
        raw[name]=(e97[j],e165[j])
    comparisons=[]
    by_name={r['variant']:r for r in responses}
    for family in ['attention','novelty']:
        target_name=family+'_target'
        if target_name not in by_name:continue
        target=by_name[target_name]
        random_names=[family+f'_random{i}' for i in range(3) if family+f'_random{i}' in by_name]
        random=[by_name[name] for name in random_names]
        if not random:continue
        similarities=[dict(variant=r['variant'],**region_similarity(target,r)) for r in random]
        if not all(r['same_view'] and r['same_area'] for r in similarities):
            raise ValueError((label['state_id'],family,'random control lacks matching view/area'))
        random_mean=mean_metrics([r['metrics'] for r in random])
        random_quality=mean_metrics([r['quality'] for r in random])
        random_values=[r['metrics']['interaction_rms'] for r in random]
        et97,et165=raw[target_name]
        er97=np.mean([raw[name][0] for name in random_names],axis=0)
        er165=np.mean([raw[name][1] for name in random_names],axis=0)
        row=dict(**basic,target_family=family,target=target,
                 random_count=len(random),random_unique_regions=len({tuple(sorted(r['indices'])) for r in random}),
                 random_region_comparisons=similarities,random_mean_metrics=random_mean,
                 random_mean_quality=random_quality,target_minus_random_quality=subtract_metrics(target['quality'],random_quality),
                 target_minus_random_mean_metrics=subtract_metrics(target['metrics'],random_mean),
                 target_minus_random_mean_response=response_metrics(et97-er97,et165-er165,baseline_delta),
                 target_interaction_exceeds_random_max=bool(target['metrics']['interaction_rms']>max(random_values)),
                 random_interaction_min=float(min(random_values)),random_interaction_max=float(max(random_values)))
        if 'fixed_attention' in by_name:
            fixed=by_name['fixed_attention'];similarity=region_similarity(target,fixed)
            row.update(fixed_attention=fixed,fixed_region_comparison=similarity,
                       target_minus_fixed_metrics=subtract_metrics(target['metrics'],fixed['metrics']),
                       target_minus_fixed_quality=subtract_metrics(target['quality'],fixed['quality']))
        comparisons.append(row)
    return dict(**basic,metadata=meta,valid_variants=list(regions),invalid_variants=[name for j,name in enumerate(variant_names) if not valid[j]],
                original_budget_delta_rms=rms(baseline_delta),responses=responses,comparisons=comparisons)


def group_summary(comparisons):
    summaries=[]
    keys=['interaction_rms','lost_delta_component','interaction_along_original_budget_delta',
          'interaction_first2_rms','interaction_last6_rms','interaction_left_grip_first2_signed','interaction_right_grip_first2_signed']
    for family in ['attention','novelty']:
        for target in [1,0,-1]:
            rr=[r for r in comparisons if r['target_family']==family and r['delta_sr']==target]
            if not rr:continue
            summary=dict(target_family=family,delta_sr=target,n_states=len(rr),
                         n_scenes=len({r['group'] for r in rr}),
                         target_exceeds_all_random_count=sum(r['target_interaction_exceeds_random_max'] for r in rr),
                         all_random_regions_distinct_count=sum(r['random_unique_regions']==r['random_count'] for r in rr),
                         fixed_same_view_count=sum(r.get('fixed_region_comparison',{}).get('same_view',False) for r in rr),contrasts={})
            for key in keys:
                values=[r['target_minus_random_mean_metrics'][key] for r in rr if r['target_minus_random_mean_metrics'][key] is not None]
                summary['contrasts'][key]=dict(n=len(values),mean=float(np.mean(values)) if values else None,
                                               median=float(np.median(values)) if values else None,min=float(min(values)) if values else None,max=float(max(values)) if values else None)
            summaries.append(summary)
    return summaries


def report(result):
    rows=result['comparisons'];n=len(result['states']);counts=result['label_counts']
    lines=['# 局部V内容干预：预算特异的早期动作响应','',
           f"{n}个既有开发状态：{counts['positive']}救回、{counts['harmful']}有害、{counts['tie']}不变。没有新SR rollout，没有完整后缀输出，没有阈值/特征搜索。",
           '固定比较两种区域：当前attention目标、attention×novelty目标；各自对3个同相机等面积随机区域，另记录固定平均attention区域。无效槽被排除，重合区域与复用次数显式保留。',
           '令 E97/E165=干预后的第三步clean−对应未干预clean；预算交互 I=E165−E97。非零I说明这次局部V干预在两预算分支产生不同的早期作用，不能说明哪个预算最终更好。',
           '事先固定主量 lost_delta_component=−<I,D>/||D||²，其中D是未干预165−97的第三步clean差。正表示移除局部内容削弱原预算差；它不等于提高165收益。左右夹爪数值为动作z-score坐标差，没有使用proprio，也不把正负直接称为抓取/释放。',
           '3个随机区域是同一状态的重复控制，不是3个独立环境样本；本报告无显著性检验。固定attention区域可能跨相机，跨view时仅作位置对照。','',
           '|目标|状态|原配对标签|view|有效随机/不同区域|I RMS 目标/随机均值|目标−随机 lost component|目标−随机 I前2/后6 RMS|目标−随机 左/右夹爪前2均值|固定区域同view|',
           '|---|---|---:|---|---|---|---:|---|---|---|']
    fmt=lambda v:'NA' if v is None else f'{v:.3g}'
    for row in rows:
        target=row['target']['metrics'];rand=row['random_mean_metrics'];c=row['target_minus_random_mean_metrics']
        name=f"{row['task']}/{row['scene']}/p{row['index']}"
        same=row.get('fixed_region_comparison',{}).get('same_view')
        lines.append(f"|{row['target_family']}|{name}|{row['delta_sr']:+d}|{row['target']['view']}|{row['random_count']}/{row['random_unique_regions']}|"+
                     f"{fmt(target['interaction_rms'])}/{fmt(rand['interaction_rms'])}|{fmt(c['lost_delta_component'])}|"+
                     f"{fmt(c['interaction_first2_rms'])}/{fmt(c['interaction_last6_rms'])}|"+
                     f"{fmt(c['interaction_left_grip_first2_signed'])}/{fmt(c['interaction_right_grip_first2_signed'])}|{same}|")
    lines+=['','## 每类标签的状态内目标−随机差（描述性）','',
            '|目标|标签|状态/场景数|I RMS差中位数|lost component差中位数|目标I高于全部随机的状态数|','|---|---:|---|---:|---:|---:|']
    for r in result['group_summary']:
        lines.append(f"|{r['target_family']}|{r['delta_sr']:+d}|{r['n_states']}/{r['n_scenes']}|"+
                     f"{fmt(r['contrasts']['interaction_rms']['median'])}|{fmt(r['contrasts']['lost_delta_component']['median'])}|{r['target_exceeds_all_random_count']}|")
    lines+=['','## 关键状态的干预强度及固定图位置对照','',
            'V扰动只在被替换的4个patch上计量；budget列为97/165。attention质量来自选择区域的common33 layer2图，不能冒充fresh层7/29的注意力质量。强度差异不通过拟合或比值消除，应与动作响应共同解释。',
            '固定平均attention区域可跨相机；下面target−fixed的lost差只作位置偏置描述。','',
            '|目标/状态|V RMS97 目标/随机均值|V RMS165 目标/随机均值|layer2 attention质量 目标/随机均值|target−fixed lost差|fixed同view|',
            '|---|---|---|---|---:|---|']
    for r in rows:
        selected=(r['task']=='hanging_mug' and ((r['scene'] in [8,9] and r['index']==6) or (r['scene']==3 and r['index']==32))) or (r['task']=='handover_block' and r['index']==1)
        if not selected:continue
        a,b=r['target']['quality'],r['random_mean_quality']
        fixed=r.get('target_minus_fixed_metrics',{}).get('lost_delta_component')
        name=f"{r['target_family']}/{r['task']}/{r['scene']}/p{r['index']}"
        lines.append('|'+name+'|'+f"{fmt(a['v_change_rms97'])}/{fmt(b['v_change_rms97'])}|"+
                     f"{fmt(a['v_change_rms165'])}/{fmt(b['v_change_rms165'])}|"+
                     f"{fmt(a['selection_layer2_attention_mass'])}/{fmt(b['selection_layer2_attention_mass'])}|"+
                     f"{fmt(fixed)}|{r.get('fixed_region_comparison',{}).get('same_view')}|")
    lines+=['','## 同任务同阶段的关键对照','',
            'mug8 p6救回与mug9 p6不变应逐一比较目标−随机和目标−固定区域的方向，不只比较最大RMS；hand p1救回与p5/p21不变，以及mug3 p32害例同样保留。',
            '如果目标作用与同view随机相近，支持的是一般局部内容敏感性，不能宣称选定视觉区域具有额外作用。即使目标明显更强，也只支持此次V干预与早期预算交互有关；还不是自然视觉变化、完整动作后果或升预算收益的因果结论。',
            '完整每区域两预算响应、预算交互、前2/后6与左右夹爪方向、区域重叠和固定attention对照均见JSON/CSV。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    labels=read(args.root/'LABELS.json')['rows']
    results=[analyze_state(r,args.root/'features'/r['state_id']) for r in labels]
    comparisons=[r for s in results for r in s['comparisons']]
    result=dict(states=results,comparisons=comparisons,group_summary=group_summary(comparisons),
                label_counts=dict(positive=sum(r['delta_sr']>0 for r in labels),harmful=sum(r['delta_sr']<0 for r in labels),tie=sum(r['delta_sr']==0 for r in labels)),
                formulas=dict(response='intervention clean third step - corresponding unmodified clean third step',
                              budget_interaction='response165-response97',
                              signed_projection='dot(I,baseline165-baseline97)/(norm(baseline_delta)*sqrt(8*14))',
                              primary_lost_delta_component='-dot(I,D)/sum(D**2), D=unmodified clean165-clean97; positive attenuates the original early budget gap, not a benefit label',
                              scalar_random_contrast='target scalar - mean of its valid same-view same-area random scalars',
                              response_random_contrast='metrics of target response vector minus mean random response vector'),
                caveat='Outcome-selected development states. No fitted thresholds, independent validation, full-suffix effects, new rollout SR, or deployment benefit claim.')
    out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    (out/'INTERVENTION_RESULTS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    flat=[]
    for state in results:
        for row in state['responses']:
            flat.append({k:row[k] for k in ['state_id','task','scene','group','index','delta_sr','variant','view','view_id','unique_id']}|
                        dict(region_indices=json.dumps(row['indices']),region_box=json.dumps(row['box']))|row['metrics']|
                        {'quality_'+k:v for k,v in row['quality'].items()})
    with (out/'intervention_responses.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    (out/'REPORT_ZH.md').write_text(report(result))
    (out/'COMPLETE.json').write_text(json.dumps(dict(states=len(results),valid_variant_rows=len(flat),target_comparisons=len(comparisons)),indent=2)+'\n')
    print(json.dumps(dict(states=len(results),valid_variant_rows=len(flat),target_comparisons=len(comparisons),label_counts=result['label_counts']),indent=2))


if __name__=='__main__':main()
