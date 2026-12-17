"""Fixed video-native Q/K/V exploration, with phase and context controls.

No action suffix, label fit, best-head/view selection, or classifier is used.
Patch summaries are independently aggregated in float64, per layer and then
over three fixed ten-layer bands. Natural previous observations are candidate
inputs; re-encoding the previous image with current context is diagnostic only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EPS = 1e-12
BANDS = ((0, 10), (10, 20), (20, 30))
BAND_NAMES = ('layers0_9', 'layers10_19', 'layers20_29')
STATIC = ('entropy', 'value_dispersion')
HISTORY = ('q_novelty', 'k_novelty', 'v_novelty', 'attention_js',
           'routing_read_mismatch', 'content_read_mismatch', 'joint_read_mismatch')
HISTORY_PATCHES = ('q_novelty_patch', 'k_novelty_patch', 'v_novelty_patch', 'attention_js_patch',
                   'routing_delta_mse_patch', 'content_delta_mse_patch', 'joint_delta_mse_patch')
PRIMARY = ('value_dispersion', 'joint_read_mismatch')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arr(features, key, shape):
    x = np.asarray(features[key], dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError((key, x.shape, shape, 'shape or nonfinite'))
    return x


def bounded(x, lo, hi, name, tolerance=2e-5):
    if x.min() < lo-tolerance or x.max() > hi+tolerance:
        raise ValueError((name, float(x.min()), float(x.max()), lo, hi))


def band_mean(layer):
    return np.stack([layer[...,start:stop].mean(-1) for start,stop in BANDS],axis=-1)


def verify_aggregation(expected, saved, name):
    error=float(np.max(np.abs(expected-saved)))
    if not np.allclose(expected,saved,atol=2e-6,rtol=3e-5):
        raise ValueError((name,'patch/layer/band aggregation mismatch',error))
    return error


def describe(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(count=int(x.size),mean=float(x.mean()),median=float(np.median(x)),
                minimum=float(x.min()),maximum=float(x.max()),values=x.tolist())


def analyze_state(label, folder):
    metadata=read(folder/'METADATA.json'); receipt=read(folder/'COMPLETE.json')
    for name,expected in [('static_names',STATIC),('history_names',HISTORY)]:
        if tuple(metadata[name]) != expected:
            raise ValueError((name,metadata[name],expected))
    if tuple(tuple(x) for x in metadata['bands']) != BANDS:
        raise ValueError('Fixed band definitions changed')
    if metadata['num_layers']!=30 or metadata['num_tokens']!=120:
        raise ValueError('Native video layout changed')
    history=bool(metadata['history_valid'])
    if bool(metadata['controlled_history_valid'])!=history or receipt['history_available']!=history:
        raise ValueError('History/context-control availability disagreement')
    if history != (label['index']>0):
        raise ValueError('Expected first-plan/history split for this fixed dataset')
    for name,digest in [('FEATURES.npz','features_sha256'),('METADATA.json','metadata_sha256')]:
        if sha(folder/name)!=receipt[digest]:
            raise ValueError(('Hash mismatch',name))
    for key in ('current_kv_exact','zero_action_blocks','input_banks_unchanged'):
        if receipt[key] is not True:
            raise ValueError((key,receipt[key]))
    for key in ('natural_previous_kv_exact','controlled_previous_kv_exact','controlled_context_exact'):
        if receipt[key] is not (True if history else None):
            raise ValueError((key,receipt[key],history))
    counts=receipt['video_postblocks']
    for key,expected in [('current',30),('natural_previous',30 if history else 0),
                         ('controlled_previous',30 if history else 0)]:
        if counts[key]!=expected:
            raise ValueError((key,counts[key],expected))
    if counts['baseline_unhooked'] not in (0,30):
        raise ValueError('Unexpected baseline unhooked count')
    if receipt.get('no_op_current_kv_exact') is not None and receipt['no_op_current_kv_exact'] is not True:
        raise ValueError('Unhooked/current video KV equivalence failed')
    with np.load(folder/'FEATURES.npz',allow_pickle=False) as archive:
        f={k:archive[k] for k in archive.files}
    entropy=arr(f,'current_entropy_patch',(30,120))
    dispersion=arr(f,'current_dispersion_patch',(30,120))
    read_mse=arr(f,'current_read_mse_patch',(30,120))
    value_mse=arr(f,'current_value_mse_patch',(30,120))
    attention=arr(f,'current_attention_mean_head',(30,120,120))
    qkv_rms=arr(f,'current_qkv_rms_patch',(3,30,120))
    zero=arr(f,'current_zero_norm_fraction',(3,30))
    bounded(entropy,0,1,'entropy'); bounded(dispersion,0,1,'dispersion')
    for name,a in [('read_mse',read_mse),('value_mse',value_mse),('qkv_rms',qkv_rms)]:
        if a.min()<0:raise ValueError((name,'negative nonnegative quantity'))
    bounded(zero,0,1,'zero fractions'); bounded(attention,0,1,'mean-head attention')
    attention_sum_error=float(np.max(np.abs(attention.sum(-1)-1)))
    if attention_sum_error>2e-5:
        raise ValueError(('Attention row mass',attention_sum_error))
    # Entropy and dispersion were computed per head before averaging heads.
    # Computing entropy of mean-head attention would be a different statistic.
    static_layer=np.stack((entropy.mean(-1),dispersion.mean(-1)))
    static_band=band_mean(static_layer)
    errors=[verify_aggregation(static_layer,arr(f,'static_layer',(2,30)),'static layer'),
            verify_aggregation(static_band,arr(f,'static_band',(2,3)),'static band')]
    read_rms=np.sqrt(read_mse.mean(-1)); value_rms=np.sqrt(value_mse.mean(-1))
    denominator=np.maximum(value_rms,EPS)
    basic={k:label[k] for k in ('state_id','task','scene','group','index','delta_sr')}
    rows=[]
    for fi,name in enumerate(STATIC):
        for bi,band in enumerate(BAND_NAMES):
            rows.append(dict(**basic,source='current_static',family=name,band=band,
                role='primary_family' if name in PRIMARY else 'fixed_mechanism_diagnostic',
                value=float(static_band[fi,bi])))
    history_summaries={}
    for prefix,source in [('history_','natural_history'),('controlled_history_','controlled_history_diagnostic')]:
        if not history:
            if any(k.startswith(prefix) for k in f):
                raise ValueError('Missing history must omit its features, not fake zero')
            continue
        patches=[arr(f,prefix+key,(30,120)) for key in HISTORY_PATCHES]
        for i in range(3):bounded(patches[i],0,2,prefix+HISTORY_PATCHES[i])
        bounded(patches[3],0,1,prefix+'attention_js')
        for i in range(4,7):
            if patches[i].min()<0:raise ValueError((prefix+HISTORY_PATCHES[i],'negative MSE'))
        layer=np.stack([patches[i].mean(-1) if i<4 else np.sqrt(patches[i].mean(-1))/denominator
                        for i in range(7)])
        band=band_mean(layer)
        errors += [verify_aggregation(layer,arr(f,prefix+'layer',(7,30)),prefix+'layer'),
                   verify_aggregation(band,arr(f,prefix+'band',(7,3)),prefix+'band')]
        reference_zero=arr(f,prefix+'reference_zero_norm_fraction',(3,30))
        reference_rms=arr(f,prefix+'reference_qkv_rms_patch',(3,30,120))
        bounded(reference_zero,0,1,prefix+'zero fractions')
        if reference_rms.min()<0:raise ValueError('Negative reference RMS')
        history_summaries[source]=dict(layer=layer.tolist(),band=band.tolist(),
            reference_zero_norm_fraction=reference_zero.tolist(),
            reference_qkv_global_rms_by_layer=np.sqrt(np.mean(reference_rms**2,axis=-1)).tolist())
        for fi,name in enumerate(HISTORY):
            for bi,band_name in enumerate(BAND_NAMES):
                rows.append(dict(**basic,source=source,family=name,band=band_name,
                    role='context_diagnostic' if source!='natural_history' else
                         'primary_family' if name in PRIMARY else 'fixed_mechanism_diagnostic',
                    value=float(band[fi,bi])))
    return dict(**basic,short_name=f"{label['task']}/{label['scene']}/p{label['index']}",
        history_available=history,metadata=metadata,rows=rows,
        layer_summary=dict(static=static_layer.tolist(),**history_summaries),
        diagnostics=dict(current_read_rms_by_layer=read_rms.tolist(),current_value_rms_by_layer=value_rms.tolist(),
            current_qkv_global_rms_by_layer=np.sqrt(np.mean(qkv_rms**2,axis=-1)).tolist(),
            current_zero_norm_fraction=zero.tolist(),value_denominator_floor_layers=int((value_rms<EPS).sum()),
            mean_head_attention_row_mass_max_error=attention_sum_error,
            maximum_patch_layer_band_aggregation_error=max(errors),
            history_zero_filled=False),
        verification=dict(current_kv_exact=True,zero_action_blocks=True,input_banks_unchanged=True,
            natural_previous_kv_exact=receipt['natural_previous_kv_exact'],
            controlled_previous_kv_exact=receipt['controlled_previous_kv_exact'],
            controlled_context_exact=receipt['controlled_context_exact'],
            no_op_current_kv_exact=receipt.get('no_op_current_kv_exact'),
            identity_control=receipt.get('identity_control'),video_postblocks=counts,
            timings_ms=receipt['timings_ms']))


def phase_summaries(states):
    output=[]
    for phase,subset in [('all_static_inventory',states),('first_plan',[s for s in states if not s['history_available']]),
                         ('has_history',[s for s in states if s['history_available']])]:
        summary=dict(phase=phase,states=len(subset),
            label_counts={str(v):sum(s['delta_sr']==v for s in subset) for v in (1,0,-1)},rows=[])
        # All-state static only provides the fixed data inventory; substantive
        # comparisons are also shown by phase, never selected by performance.
        sources=('current_static',) if phase!='has_history' else ('current_static','natural_history','controlled_history_diagnostic')
        for source in sources:
            names=STATIC if source=='current_static' else HISTORY
            for family in names:
                for band in BAND_NAMES:
                    for label in (1,0,-1):
                        rows=[r for s in subset for r in s['rows'] if r['source']==source and
                              r['family']==family and r['band']==band and r['delta_sr']==label]
                        if rows:
                            summary['rows'].append(dict(source=source,family=family,band=band,delta_sr=label,
                                state_ids=[r['state_id'] for r in rows],**describe([r['value'] for r in rows])))
        output.append(summary)
    return output


def context_diagnostics(states):
    output=[]
    subset=[s for s in states if s['history_available']]
    for family in HISTORY:
        for band in BAND_NAMES:
            pairs=[]
            for s in subset:
                rows={r['source']:r['value'] for r in s['rows'] if r['family']==family and r['band']==band}
                a,b=rows['natural_history'],rows['controlled_history_diagnostic']
                pairs.append(dict(state_id=s['state_id'],natural=a,controlled_diagnostic=b,
                                  controlled_minus_natural=b-a))
            differences=[p['controlled_minus_natural'] for p in pairs]
            output.append(dict(family=family,band=band,pairs=pairs,
                signed_change=describe(differences),absolute_change=describe(np.abs(differences)),
                policy='Same readout under old-image/current-context intervention; never substituted as preferred online candidate'))
    return output


def fixed_cases(states):
    keys=(('hanging_mug',8,6),('hanging_mug',9,6),
          ('handover_block',3,1),('handover_block',3,5),('handover_block',3,21))
    lookup={(s['task'],s['scene'],s['index']):s for s in states}
    out=[]
    for source,names in [('current_static',STATIC),('natural_history',HISTORY),('controlled_history_diagnostic',HISTORY)]:
        for family in names:
            for band in BAND_NAMES:
                values=[]
                for key in keys:
                    if key not in lookup:continue
                    s=lookup[key];rows=[r for r in s['rows'] if r['source']==source and r['family']==family and r['band']==band]
                    if rows:values.append(dict(short_name=s['short_name'],state_id=s['state_id'],delta_sr=s['delta_sr'],value=rows[0]['value']))
                out.append(dict(source=source,family=family,band=band,values=values))
    return out


def report(result):
    fmt=lambda v:'NA' if v is None else f'{v:.6g}'
    phases={p['phase']:p for p in result['phase_summaries']}
    def median(phase,source,family,band,label):
        rows=[r for r in phases[phase]['rows'] if r['source']==source and r['family']==family and r['band']==band and r['delta_sr']==label]
        return rows[0]['median'] if rows else None
    lines=['# 第十轮：视频 DiT 原生 Q/K/V 的固定读出探索','',
        f"本轮覆盖 {len(result['states'])} 个既有配对开发状态：静态视频读出用于全部状态，时序读出只用于 {result['verification_summary']['history_states']} 个有历史的状态。首个 plan 无历史，相关字段缺省，没有补零。没有新增 rollout、SR、分类器训练或最佳 head/相机选择。",
        '捕获的是当前观测在 t=0 的视频 DiT 原生 Q/K/V：Q、K 已经过模型归一与 RoPE，V 来自原生 value 投影，覆盖全部 30 层、所有头和 120 个图像 token。此路径没有生成未来世界，也没有使用 action 后缀；后层视频表征会受 prompt/proprio 条件影响。',
        '预定三段为 layer 0–9、10–19、20–29，每层固定聚合后再等权平均十层。两个主读出族为当前 attention 加权 V 分散度，以及自然历史的联合读取差。其余七个族按固定次序完整展示，用作机制诊断和探索，不选择表现最好的一列宣布成功。','',
        '## 固定定义','',
        'A=softmax(QKᵀ/√d)。entropy 是每头每 query 的 H(A)/log120，再均头；它描述注意力分布宽度，不是经过校准的不确定性。value_dispersion 是每头的 max(E_A||V||²−||AV||²,0)/max(E_A||V||²,ε) 再均头，表示被读取 value 的分散程度。',
        'Q/K/V novelty 为同层、同头、同位置新旧张量的 1−cosine，attention_js 为新旧注意力分布的 JS/log2。另定义 A_cross=softmax(Q_cur K_oldᵀ/√d)，固定当前 query、只换旧 key。routing mismatch 比较 A_cur V_cur 与 A_cross V_cur；content mismatch 比较 A_cur V_cur 与 A_cur V_old；joint mismatch 比较 A_cur V_cur 与 A_cross V_old。这里的 A_cross 不同于用于 JS 的 A_old=softmax(Q_old K_oldᵀ/√d)。三者均先取层内全 head/query/dim 的差值 RMS，再除以当前 V 的全 head/token/dim RMS；没有用可能发生抵消的 AV RMS 作分母。',
        '自然历史使用上次 plan 原本的图像与条件，是可在线缓存的候选。控制历史只将上次图像配上当前 proprio/prompt 重新编码，额外 prefill 仅供本轮条件混杂诊断。不能根据标签把这个离线版本替换为更好的在线候选。','',
        '## 阶段分层','',
        '|阶段|状态数|救回|有害|无变化|','|---|---:|---:|---:|---:|']
    for name in ('first_plan','has_history'):
        p=phases[name];c=p['label_counts'];lines.append(f"|{name}|{p['states']}|{c['1']}|{c['-1']}|{c['0']}|")
    lines += ['', '## 静态固定矩阵：按阶段、标签的中位数','',
        '|读出族|层段|首 plan 救回|首 plan 有害|首 plan 不变|有历史救回|有历史有害|有历史不变|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for family in STATIC:
        for band in BAND_NAMES:
            values=[median(phase,'current_static',family,band,label) for phase in ('first_plan','has_history') for label in (1,-1,0)]
            lines.append('|'+ '|'.join([family,band]+[fmt(v) for v in values])+'|')
    lines += ['', '## 自然历史固定矩阵：有历史状态的标签中位数','',
        '|读出族|层段|救回|有害|无变化|','|---|---|---:|---:|---:|']
    for family in HISTORY:
        for band in BAND_NAMES:
            values=[median('has_history','natural_history',family,band,label) for label in (1,-1,0)]
            lines.append('|'+ '|'.join([family,band]+[fmt(v) for v in values])+'|')
    lines += ['', '## 两个主读出族的全部状态','',
        '|状态|标签|V 分散早段|V 分散中段|V 分散晚段|自然历史联合差早段|联合差中段|联合差晚段|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in result['states']:
        values=[]
        for source,family in [('current_static','value_dispersion'),('natural_history','joint_read_mismatch')]:
            for band in BAND_NAMES:
                rows=[r for r in s['rows'] if r['source']==source and r['family']==family and r['band']==band]
                values.append(rows[0]['value'] if rows else None)
        lines.append('|'+ '|'.join([s['short_name'],f"{s['delta_sr']:+d}"]+[fmt(v) for v in values])+'|')
    lines += ['', '## 预定案例对照','',
        'mug8p6 救回与 mug9p6 不变是同任务、同 plan 索引的关键对照。handover p1 救回与 p5/p21 不变的阶段不同，仅并列描述；不能把它们当严格阶段匹配。以下保持全部族/层段的原次序。', '',
        '|来源|读出族|层段|mug8p6 救回|mug9p6 不变|handover p1 救回|handover p5 不变|handover p21 不变|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    names=('hanging_mug/8/p6','hanging_mug/9/p6','handover_block/3/p1','handover_block/3/p5','handover_block/3/p21')
    for row in result['fixed_case_comparisons']:
        if row['source']=='controlled_history_diagnostic':continue
        lookup={v['short_name']:v['value'] for v in row['values']}
        lines.append('|'+ '|'.join([row['source'],row['family'],row['band']]+[fmt(lookup.get(n)) for n in names])+'|')
    lines += ['', '## 当前条件重编码旧图的影响（诊断）','',
        '|读出族|层段|控制值−自然值中位|差值绝对值中位|最大绝对差|','|---|---|---:|---:|---:|']
    for row in result['context_diagnostics']:
        lines.append(f"|{row['family']}|{row['band']}|{fmt(row['signed_change']['median'])}|{fmt(row['absolute_change']['median'])}|{fmt(row['absolute_change']['maximum'])}|")
    v=result['verification_summary']
    lines += ['', '差异说明这个读出会受到新旧 proprio/prompt 条件变化影响，不能将自然历史中的变化全部称为视觉内容变化；差异小也不自动证明任务收益。所有控制值和自然值逐状态保存在 JSON/CSV。','',
        '## 实现与解释边界','',
        f"当前视频捕获/原生返回 KV 一致 {v['current_kv_exact']}/{v['states']}；有历史的自然与控制 KV 及当前 context 均一致 {v['history_states']}/{v['history_states']}；action block 执行数为 0。patch→层→band 的 CPU 重算最大绝对差为 {fmt(v['maximum_aggregation_error'])}，当前 V 分母触及固定 ε 的层数为 {v['value_denominator_floor_layers']}。",
        '特征捕获、QK/softmax、读出比较与保存均有成本；当前观测 prefill 本来存在，但重新计算这些读出不等于免费。控制旧图重编码属于离线诊断额外成本，不能计作可免费获得的在线特征。',
        '这些量是视频网络内在结构与变化的读出，不是未来世界预测误差、成功概率或计算价值的直接测量。当前路径只读图像，尚未把这些读出与实际动作修正建立因果联系。所有状态均来自既有预算干预结果选定的开发集，任务和阶段严重不平衡；须保留首 plan/有历史分层与关键同阶段对照，不凭汇总均值宣称动态预算有效。',
        '完整固定矩阵见 video_qkv_features.csv；层级数值、条件诊断和实现回执见 VIDEO_QKV_RESULTS.json。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    states=[analyze_state(label,args.root/'features'/label['state_id'])
            for label in read(args.root/'LABELS.json')['rows']]
    verification=dict(states=len(states),history_states=sum(s['history_available'] for s in states),
        current_kv_exact=len(states),zero_action_block_states=len(states),input_bank_unchanged_states=len(states),
        unhooked_baseline_exact_states=sum(s['verification']['no_op_current_kv_exact'] is True for s in states),
        maximum_aggregation_error=max(s['diagnostics']['maximum_patch_layer_band_aggregation_error'] for s in states),
        maximum_mean_head_attention_mass_error=max(s['diagnostics']['mean_head_attention_row_mass_max_error'] for s in states),
        value_denominator_floor_layers=sum(s['diagnostics']['value_denominator_floor_layers'] for s in states),
        history_zero_fill_used=False,readout_rows=sum(len(s['rows']) for s in states))
    result=dict(states=states,verification_summary=verification,phase_summaries=phase_summaries(states),
        context_diagnostics=context_diagnostics(states),fixed_case_comparisons=fixed_cases(states),
        fixed_families=dict(static=list(STATIC),history=list(HISTORY),bands=[list(b) for b in BANDS]),
        primary_families=['current value_dispersion','natural-history joint_read_mismatch'],
        policy='Fixed full family/band matrix; no classifier, sign/threshold fitting, best head/view/band selection, or preferred context substitution',
        data_scope='All42 outcome-selected development states; static all42, temporal history32, firstplan10 split; no new rollout or independent SR validation',
        video_scope='Current-frame-only t=0 video prefill Q/K/V; not future prediction, action query, or isolated causal world value')
    output=args.root/'results';output.mkdir(parents=True,exist_ok=True)
    (output/'VIDEO_QKV_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows=[r for s in states for r in s['rows']]
    with (output/'video_qkv_features.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'REPORT_ZH.md').write_text(report(result))
    (output/'COMPLETE.json').write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
