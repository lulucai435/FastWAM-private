"""Fixed spatial alignment of video changes and native action world attention.

Actual joint-attention mass is retained. Fixed within-camera border/interior
permutations test spatial alignment; a label-free all-state mean attention
template diagnoses positional bias. Neither is an independent environment test.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
EPS=1e-12
BANDS=((0,10),(10,20),(20,29))
BAND_NAMES=('video0_9_action1_10','video10_19_action11_20','video20_28_action21_29')
KINDS=('joint_read_change','content_only_fixed_video_routing','same_layer_v_cosine_novelty')
METRICS=('weighted','uniform','enrichment','shuffle_mean','local_alignment')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arr(f,k,shape):
    x=np.asarray(f[k],dtype=np.float64)
    if x.shape!=shape or not np.isfinite(x).all():raise ValueError((k,x.shape,shape,'nonfinite or shape'))
    return x


def describe(values):
    x=np.asarray(values,dtype=float)
    return dict(count=int(x.size),mean=float(x.mean()),median=float(np.median(x)),
                minimum=float(x.min()),maximum=float(x.max()),values=x.tolist())


def pool(x):
    return np.stack([x[...,a:b].mean(-1) for a,b in BANDS],axis=-1)


def load_permutations(root):
    record=read(root/'PERMUTATIONS.json'); p=np.asarray(record['permutations'],dtype=int)
    if p.shape!=(32,120) or record['seed']!=20261114:raise ValueError('Fixed permutation protocol changed')
    strata=record['strata'];flat=[v for group in strata.values() for v in group]
    if sorted(flat)!=list(range(120)):raise ValueError('Strata do not partition the video layout')
    for permutation in p:
        if sorted(permutation.tolist())!=list(range(120)):raise ValueError('Not a bijection')
        for indices in strata.values():
            if sorted(permutation[indices].tolist())!=sorted(indices):raise ValueError('Permutation crosses a stratum')
    return record,p


def load_state(label,root,pins):
    folder=root/'features'/label['state_id'];receipt=read(folder/'COMPLETE.json');meta=read(folder/'METADATA.json')
    for name,key in [('FEATURES.npz','features_sha256'),('METADATA.json','metadata_sha256')]:
        if sha(folder/name)!=receipt[key]:raise ValueError(('Hash mismatch',name))
    for key in ('native_prediction_exact','native_input_tensors_unchanged'):
        if receipt[key] is not True:raise ValueError((key,receipt[key]))
    if receipt['postblocks']!=dict(video=30,unhooked_action=30,observed_action=30,readout=0):
        raise ValueError('Unexpected collector computation')
    with np.load(folder/'FEATURES.npz',allow_pickle=False) as z:f={k:z[k] for k in z.files}
    weights=arr(f,'action_world_weight_patch',(30,120));mass=arr(f,'action_world_mass',(30,))
    if weights.min()<0 or mass.min()<0 or mass.max()>1+2e-6:raise ValueError('Invalid joint-world probability mass')
    if not np.allclose(weights.sum(-1),mass,atol=2e-6,rtol=2e-6):raise ValueError('Weights are not actual joint world attention')
    source=Path(receipt['source_video_features_path']);digest=receipt['source_video_features_sha256']
    if source.parent.name!=label['state_id'] or pins['files'].get(str(source))!=digest or sha(source)!=digest:
        raise ValueError('Pinned video source mismatch')
    with np.load(source,allow_pickle=False) as z:video={k:z[k] for k in z.files}
    history=receipt['history_available'];
    if history!=(label['index']>0):raise ValueError('Unexpected history availability')
    value_mse=arr(video,'current_value_mse_patch',(30,120))
    if value_mse.min()<0:raise ValueError('Negative current V energy')
    for prefix in ('history_','controlled_history_'):
        for key in ('joint_delta_mse_patch','content_delta_mse_patch','v_novelty_patch'):
            if history:
                x=arr(video,prefix+key,(30,120))
                if x.min()<0:raise ValueError('Negative source change map')
            elif prefix+key in video:raise ValueError('History must be absent, not fake zero')
    basic={k:label[k] for k in ('state_id','task','scene','group','index','delta_sr')}
    return dict(**basic,short_name=f"{label['task']}/{label['scene']}/p{label['index']}",
        history_available=history,weights=weights,mass=mass,video=video,metadata=meta,receipt=receipt,
        diagnostics=dict(world_mass_by_action_layer=mass.tolist(),
            mean_world_mass_by_paired_band=pool(mass[1:]).tolist(),
            world_weight_mass_max_error=float(np.abs(weights.sum(-1)-mass).max()),
            world_mass_floor_layers=int((mass<EPS).sum()),source_video_features_sha256=digest))


def template_attention(states):
    weights=np.stack([s['weights'] for s in states]);mass=np.stack([s['mass'] for s in states])
    valid=mass>=EPS; counts=valid.sum(0)
    conditional=weights/np.maximum(mass[...,None],EPS)
    template=(conditional*valid[...,None]).sum(0)/np.maximum(counts[:,None],1)
    template[counts==0]=1/120
    if not np.allclose(template.sum(-1),1,atol=4e-6,rtol=4e-6):raise ValueError('Template loses layer mass')
    return template,dict(valid_states_by_layer=counts.tolist(),fallback_uniform_layers=int((counts==0).sum()),
        definition='Mean across all42 states of actual attention divided by its layer world mass, then multiply current state mass; no labels; includes target state and is not independent',
        normalized_template_by_layer_patch=template.tolist())


def score_map(weight,change,denominator,linear,permutations):
    # Rows correspond to video l=0..28 paired with action l+1. Novelty uses
    # same-layer video/action j=l+1 but shares these fixed band row indices.
    mass=weight.sum(-1)
    raw=np.sum(weight*change,axis=-1)
    uniform_raw=mass*change.mean(-1)
    shuffled_raw=np.einsum('lj,lpj->pl',weight,change[:,permutations])
    transform=lambda x:x if linear else np.sqrt(np.maximum(x,0))/denominator
    weighted=transform(raw);uniform=transform(uniform_raw);shuffled=transform(shuffled_raw)
    enrichment=weighted/np.maximum(uniform,EPS)-1
    shuffle_mean=shuffled.mean(0);alignment=weighted-shuffle_mean
    layer=dict(weighted=weighted,uniform=uniform,enrichment=enrichment,shuffle_mean=shuffle_mean,local_alignment=alignment)
    bands={k:pool(v) for k,v in layer.items()};shuffle_bands=pool(shuffled)
    return dict(layer={k:v.tolist() for k,v in layer.items()},band={k:v.tolist() for k,v in bands.items()},
        shuffle_band_values=shuffle_bands.tolist(),
        shuffle_below_actual_by_band=np.sum(shuffle_bands<bands['weighted'],axis=0).tolist(),
        shuffle_equal_actual_by_band=np.sum(shuffle_bands==bands['weighted'],axis=0).tolist(),
        uniform_denominator_floor_layers=int((uniform<EPS).sum()),
        value_denominator_floor_layers=0 if linear else int((denominator<=EPS).sum()))


def analyze_states(states,template,permutations,camera_indices):
    for state in states:
        state['diagnostics']['camera_world_mass_by_layer']={name:state['weights'][:,indices].sum(-1).tolist()
            for name,indices in camera_indices.items()}
        state['rows']=[];state['readouts']=[]
        if not state['history_available']:continue
        v=state['video'];base={k:state[k] for k in ('state_id','task','scene','group','index','delta_sr')}
        denominator=np.maximum(np.sqrt(np.mean(v['current_value_mse_patch'][:29].astype(float),axis=-1)),EPS)
        for prefix,source in [('history_','natural_history'),('controlled_history_','controlled_history_diagnostic')]:
            for kind in KINDS:
                linear=kind=='same_layer_v_cosine_novelty'
                change=(v[prefix+'v_novelty_patch'][1:30] if linear else
                        v[prefix+('joint_delta_mse_patch' if kind=='joint_read_change' else 'content_delta_mse_patch')][:29]).astype(float)
                for mode,w in [('actual_action',state['weights'][1:30]),
                               ('mean_position_template',template[1:30]*state['mass'][1:30,None])]:
                    values=score_map(w,change,denominator,linear,permutations)
                    state['readouts'].append(dict(source=source,kind=kind,weight_mode=mode,**values))
                    for bi,band in enumerate(BAND_NAMES):
                        row=dict(**base,source=source,kind=kind,weight_mode=mode,band=band,
                            role='primary' if source=='natural_history' and kind=='joint_read_change' and mode=='actual_action' else 'diagnostic',
                            units='attention_weighted_cosine_novelty' if linear else 'current_V_RMS_normalized_read_difference')
                        row.update({k:values['band'][k][bi] for k in METRICS})
                        row.update(world_mass=float(pool(state['mass'][1:])[bi]),
                            shuffle_below_actual=values['shuffle_below_actual_by_band'][bi],
                            shuffle_equal_actual=values['shuffle_equal_actual_by_band'][bi],
                            uniform_floor_layers=values['uniform_denominator_floor_layers'],
                            value_floor_layers=values['value_denominator_floor_layers'])
                        state['rows'].append(row)


def summaries(states):
    rows=[r for s in states for r in s['rows']];out=[]
    for source in ('natural_history','controlled_history_diagnostic'):
        for kind in KINDS:
            for mode in ('actual_action','mean_position_template'):
                for band in BAND_NAMES:
                    for metric in ('weighted','local_alignment','enrichment'):
                        for label in (1,0,-1):
                            chosen=[r for r in rows if r['source']==source and r['kind']==kind and r['weight_mode']==mode and r['band']==band and r['delta_sr']==label]
                            if chosen:out.append(dict(source=source,kind=kind,weight_mode=mode,band=band,metric=metric,delta_sr=label,
                                state_ids=[r['state_id'] for r in chosen],**describe([r[metric] for r in chosen])))
    return out


def report(result):
    fmt=lambda v:f'{v:.6g}'
    lines=['# 第十一轮：视频变化与动作世界读取位置的对齐','',
        '主读出固定为自然历史 joint 视频读取变化经实际动作注意力加权的值，以及该值减去 32 次分层置换均值的局部对齐量；两项同时保留，不选择其中表现最好者。uniform、enrichment 为组成量，content-only、same-layer V novelty、控制历史和平均位置模板仅作预定诊断。',
        '每个视频层 l=0..28 的变化 patch 图配动作层 l+1，动作注意力取第一次原生去噪的前 8 个 query、全部头在 joint softmax 中分配给 120 个 world token 的平均概率，保留 action/world 的竞争质量，未重新归一到 world 条件分布。',
        '主值每层为 sqrt(sum_j(w_j×delta_mse_j))/RMS(V_current)。uniform 使用该层实际 world mass/120；enrichment=weighted/max(uniform,ε)−1。固定层段对应视频 0–9、10–19、20–28，先计算每层分数或比例，再均层。',
        '32 次固定置换保持权重不动，仅在每相机的 border/interior 内分别打乱变化图；同一组映射用于全部状态、层和控制。它保持相机与边框/内部的注意力质量，用来检查局部对齐，不能将 32 次置换当作环境样本或成功概率。',
        'content_only_fixed_video_routing 使用固定视频路由下换 V 的读出差，不能叫纯 V novelty。独立 same-layer V novelty 对照使用视频/动作同层 j=1..29 的 cosine novelty，直接 sum(w×novelty)，不取平方根、不除 V RMS；其量级不能与主读出比较，只能对照状态排序与局部对齐。','',
        f"共 {len(result['states'])} 个已有配对开发状态，{result['verification_summary']['history_states']} 个有历史状态进入时序分析。10 个首 plan 不补零，也不混入时序标签汇总。",'',
        '## 主读出的全部有历史状态','',
        '|状态|已有标签|层段|weighted|uniform|enrichment|32置换均值|局部对齐量|低于实际值的置换数/32|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for s in result['states']:
        for r in s['rows']:
            if r['role']!='primary':continue
            lines.append('|'+ '|'.join([s['short_name'],f"{s['delta_sr']:+d}",r['band']]+[fmt(r[k]) for k in METRICS]+[str(r['shuffle_below_actual'])])+'|')
    lines += ['', '## 主读出按已有标签的描述分布','',
        '|层段|读出|标签|状态数|均值|中位|最小/最大|','|---|---|---:|---:|---:|---:|---|']
    for r in result['outcome_summary']:
        if r['source']!='natural_history' or r['kind']!='joint_read_change' or r['weight_mode']!='actual_action':continue
        lines.append(f"|{r['band']}|{r['metric']}|{r['delta_sr']:+d}|{r['count']}|{fmt(r['mean'])}|{fmt(r['median'])}|{fmt(r['minimum'])}/{fmt(r['maximum'])}|")
    lines += ['', '## 预定案例与控制','',
        '以下保留 mug8p6 救回/mug9p6 不变、handover p1 救回/p5/p21 不变，以及全部六个有害状态。handover 对照跨阶段，不视作严格阶段匹配。数值为局部对齐量；weighted、uniform、enrichment、32 次置换值及控制历史完整保存在 CSV/JSON。', '',
        '|状态|标签|诊断/主信号|权重|层段|weighted|局部对齐量|','|---|---:|---|---|---|---:|---:|']
    fixed={('hanging_mug',8,6),('hanging_mug',9,6),('handover_block',3,1),('handover_block',3,5),('handover_block',3,21)}
    for s in result['states']:
        if (s['task'],s['scene'],s['index']) not in fixed and s['delta_sr']!=-1:continue
        for r in s['rows']:
            if r['source']!='natural_history':continue
            lines.append(f"|{s['short_name']}|{s['delta_sr']:+d}|{r['kind']}|{r['weight_mode']}|{r['band']}|{fmt(r['weighted'])}|{fmt(r['local_alignment'])}|")
    lines += ['', '## 平均位置模板与条件控制的解释','',
        '位置模板在全部 42 个状态上，将实际权重除以各自层 world mass 后无标签均值，再乘回当前状态质量。它包含被检查状态自身，只是固定位置偏置诊断，不是独立模型或验证。若实际对齐与模板相似，不能把固定位置分布的作用归为状态特异世界—动作交互。',
        '自然历史为候选；旧图使用当前 proprio/prompt 重编码的地图仅用于条件变化诊断。全部控制保持同一公式、层段、置换，不按标签选更有利的版本。', '',
        '## 实现与边界','',
        f"原生首步 prediction 与观测捕获首步逐元素一致 {result['verification_summary']['native_exact_states']}/{len(result['states'])}，输入未改变。每状态离线采集为 30 个 video block 和两个 30-block action 首步，其中一次 action 首步只用于 hook 等价检查；读出不再执行 block。实际候选使用各 ACS 方案共同的首 30 个 action block，但捕获、softmax、矩阵读出、历史保存和聚合仍有运行开销。",
        '这不是完整动作的成功判别：较大的加权变化可对应救回、有害或无变化。step1 action 查询仍来自早期去噪，视频层 l 与动作层 l+1 的配对只是预定的局部作用路径假设，不代表已隔离完整跨层因果效应。',
        '全部 42 状态来自已有结果选定的开发集，时序部分为 2 救回、6 有害、24 无变化。没有分类器训练、阈值拟合、新增 rollout、独立验证或 SR/加速结论。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    perm_record,permutations=load_permutations(args.root);pins=read(args.root/'VIDEO_INPUTS.json')
    states=[load_state(label,args.root,pins) for label in read(args.root/'LABELS.json')['rows']]
    template,template_info=template_attention(states)
    analyze_states(states,template,permutations,perm_record['camera_indices'])
    outcome=summaries(states)
    verification=dict(states=len(states),history_states=sum(s['history_available'] for s in states),native_exact_states=len(states),input_unchanged_states=len(states),
        maximum_mass_sum_error=max(s['diagnostics']['world_weight_mass_max_error'] for s in states),
        action_mass_floor_layers=sum(s['diagnostics']['world_mass_floor_layers'] for s in states),
        history_zero_fill=False,permutations=32,permutation_sha256=sha(args.root/'PERMUTATIONS.json'),
        video_inputs_sha256=sha(args.root/'VIDEO_INPUTS.json'))
    for s in states:
        s.pop('weights');s.pop('mass');s.pop('video')
    result=dict(states=states,outcome_summary=outcome,verification_summary=verification,template_diagnostic=template_info,
        fixed_bands=[list(x) for x in BANDS],primary_readouts=['natural joint weighted','natural joint weighted minus mean32 stratified shuffle'],
        permutation_protocol=perm_record,normalization_epsilon=EPS,
        definitions=dict(action_weight='Actual joint world probability averaged over all heads and first8 queries; not world-conditional attention',
            main_alignment='Video change layer l0..28 with action layer l+1',novelty_alignment='Same video/action layer j1..29, cosine novelty direct weighted sum',
            content_control='Content-only change under fixed video routing; not pure V novelty',template='All42 label-free conditional attention mean times current mass; diagnostic and includes target state'),
        caveat='Outcome-selected development states, fixed controls, no thresholds/classifier/best-band selection/newSR; zero extra fresh does not mean zero runtime overhead')
    out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    (out/'VIDEO_ACTION_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows=[r for s in states for r in s['rows']]
    with (out/'video_action_scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'REPORT_ZH.md').write_text(report(result));(out/'COMPLETE.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
