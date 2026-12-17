"""Bounded, signed geometry of the actual third-step 97/165 fork, CPU only.

Only FEATURES and existing paired development labels are read. No DIAGNOSTIC,
complete suffix action, rollout outcome-derived predictor, GPU or fitted model.
The fixed readout definitions below precede inspecting this probe's results;
they were motivated by already examined development labels and are exploratory.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EPS = 1e-12
LEFT = list(range(6))
RIGHT = list(range(7, 13))
GRIPS = [6, 13]
NORM_EPS = 1e-8


def read(path):
    return json.loads(Path(path).read_text())


def tokens(f, key):
    a = np.asarray(f[key], float)
    if a.shape[-1] != 14 or a.size != 8*14:
        raise ValueError((key, a.shape, 'Expected one state with eight action tokens'))
    return a.reshape(8, 14)


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, float)**2)))


def cosine(a, b):
    return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+EPS))


def projection(a, b):
    """Signed displacement in the reference direction, normalized per element."""
    return float(np.sum(a*b)/((np.linalg.norm(b)+EPS)*np.sqrt(a.size)))


def coordinate_map(root, stats_override=None):
    runtime=read(root/'features/RUNTIME.json')
    stats_path=Path(stats_override) if stats_override else Path(runtime['assets']['stats'])
    stats=read(stats_path)
    arrays={f'{kind}_{field}':np.asarray(stats[kind]['default'][f'global_{field}'],float)
            for kind in ['state','action'] for field in ['mean','std']}
    if any(a.shape!=(14,) for a in arrays.values()):raise ValueError('Expected aligned default 14-dimensional global statistics')
    if any(np.any(arrays[f'{kind}_std']<=0) for kind in ['state','action']):raise ValueError('Nonpositive standard deviation')
    config=(root/'features/CONFIG.yaml').read_text()
    for marker in ['norm_default_mode: z-score','use_stepwise_action_norm: false','action_state_transforms: null']:
        if marker not in config:raise ValueError(('Unsupported recorded normalizer config',marker))
    metadata=dict(stats_path=str(stats_path),stats_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
                  formula='p_action=(p_state*(state_std+1e-8)+state_mean-action_mean)/(action_std+1e-8)',
                  output_coordinates='Action z-score coordinates, not a common physical unit across joints and grippers',
                  statistics={k:v.tolist() for k,v in arrays.items()})
    return arrays,metadata


def state_to_action(proprio, norm):
    p=np.asarray(proprio,float)
    # The state normalizer clips to [-5,5]. A saturated value would not support
    # unique inverse normalization, so fail rather than silently invent a pose.
    if np.any(np.abs(p)>=5-1e-6):raise ValueError('Clipped proprio cannot be uniquely inverted')
    return (p*(norm['state_std']+NORM_EPS)+norm['state_mean']-norm['action_mean'])/(norm['action_std']+NORM_EPS)


def features(state, f, norm):
    d = tokens(f, 'branch_clean_delta_tokens')
    shared = tokens(f, 'branch_shared_clean8')
    lo = tokens(f, 'branch_clean97_tokens')
    hi = tokens(f, 'branch_clean165_tokens')
    wlo = tokens(f, 'branch_world97_tokens')
    whi = tokens(f, 'branch_world165_tokens')
    proprio_state = np.asarray(f['proprio'], float).reshape(1, 14)
    proprio = state_to_action(proprio_state, norm)
    u = shared-proprio
    # Every reference is available before the full suffix. Adjacent differences
    # have seven entries: no artificial zero token and no future ninth token.
    velocity = np.diff(shared, axis=0)
    z = d-d.mean(0, keepdims=True)
    out, families, definitions = {}, {}, {}
    def add(key, value, family, definition):
        out[key] = float(value)
        families[key] = family
        definitions[key] = definition
    add('branch.total_rms', rms(d), 'branch_path', 'RMS(high clean step3 - low clean step3), executed eight tokens')
    for arm, cols in [('left', LEFT), ('right', RIGHT)]:
        for half, sl in [('first2', slice(0, 2)), ('last6', slice(2, 8))]:
            add(f'path.{arm}.{half}.along_shared', projection(d[sl][:, cols], u[sl][:, cols]),
                'branch_path', 'Signed branch displacement along shared clean minus current proprio; per-element normalization')
        a, b = d[:, cols], u[:, cols]
        residual = a-b*(np.sum(a*b)/(np.sum(b*b)+EPS))
        add(f'path.{arm}.orthogonal_rms', rms(residual), 'branch_path', 'Branch displacement orthogonal to shared intended arm displacement')
    el, er = np.sum(d[:, LEFT]**2), np.sum(d[:, RIGHT]**2)
    add('path.bilateral_energy_balance', 2*min(el, er)/(el+er+EPS), 'branch_path', '0 one-sided to 1 balanced arm correction; excludes grippers')
    add('path.arm_projection_product', projection(d[:, LEFT], u[:, LEFT])*projection(d[:, RIGHT], u[:, RIGHT]),
        'branch_path', 'Positive when both arm projections have the same sign, negative when opposite')

    for side, col in [('left', 6), ('right', 13)]:
        for half, sl in [('first2', slice(0, 2)), ('last6', slice(2, 8))]:
            add(f'grip.{side}.{half}.signed_delta', d[sl, col].mean(), 'branch_grip', 'Mean high-minus-low gripper coordinate change')
            add(f'grip.{side}.{half}.along_intent', np.mean(d[sl, col]*np.sign(u[sl, col])),
                'branch_grip', 'Positive pushes farther in shared gripper displacement direction; not physical grasp success')
        low_direction = lo[:, col]-proprio[0, col]
        high_direction = hi[:, col]-proprio[0, col]
        flip = low_direction*high_direction < 0
        add(f'grip.{side}.direction_flip_fraction', flip.mean(), 'branch_grip', 'Branches lie on opposite sides of current proprio; zero is relative, not a calibrated grasp threshold')
        first = int(np.flatnonzero(flip)[0]) if flip.any() else 8
        add(f'grip.{side}.first_direction_flip', first, 'branch_grip', 'First token 0..7 with opposite displacement directions; 8 means none in horizon')
        add(f'grip.{side}.shape_along_velocity', projection(z[1:, col], velocity[:, col]),
            'branch_grip', 'Centered gripper branch difference projected on the seven shared adjacent action differences')

    for scope, cols in [('arms', LEFT+RIGHT), ('grips', GRIPS)]:
        a, centered = d[:, cols], z[:, cols]
        add(f'shape.{scope}.mean_energy_fraction', len(a)*np.sum(a.mean(0)**2)/(np.sum(a*a)+EPS),
            'branch_shape', 'Fraction explained by uniform displacement across eight action tokens')
        add(f'shape.{scope}.centered_rms', rms(centered), 'branch_shape', 'RMS remaining after removing token mean')
        add(f'shape.{scope}.along_velocity', projection(centered[1:], velocity[:, cols]),
            'branch_shape', 'Centered branch displacement projected on shared action time differences')
    add('shape.first2_energy_fraction', np.sum(d[:2]**2)/(np.sum(d*d)+EPS), 'branch_shape', 'First two of eight tokens branch-difference energy fraction')

    # World readouts are isolated. Corresponding local branch-only directions
    # above are always reported so a world attribution cannot rely on a ratio.
    for scope, cols in [('left', LEFT), ('right', RIGHT), ('grips', GRIPS)]:
        add(f'world.{scope}.cos_low', cosine(d[:, cols], wlo[:, cols]), 'branch_world', 'Cosine with current layer7 world readout on the low branch')
        add(f'world.{scope}.cos_high', cosine(d[:, cols], whi[:, cols]), 'branch_world', 'Cosine with current layer29 world readout on the high branch')
        add(f'world.{scope}.along_contrast', projection(d[:, cols], (whi-wlo)[:, cols]),
            'branch_world', 'Signed projection on high-layer29 minus low-layer7 local world readouts; not a matched-layer causal world effect')
    wc = whi-wlo
    wc -= wc.mean(0, keepdims=True)
    add('world.centered_shape_cos', cosine(z, wc), 'branch_world', 'Centered branch time-shape cosine with centered world-readout contrast')

    cached = np.asarray(f['cached_clean8'], float).reshape(8, 14)
    early_move = cached-proprio
    add('control.refresh_first2', float(np.asarray(f['budget_refresh_first2_energy_share']).item()), 'control', 'Previous round pure refresh first2 share')
    add('control.grip_intent_mean', early_move[:, GRIPS].mean(), 'control', 'Previous best action-only signed gripper displacement mean')
    add('control.grip_position_mean', proprio_state[0, GRIPS].mean(), 'control', 'Current gripper state-z-score mean; no subtraction with action coordinates')
    add('control.legacy_mixed_coordinate_grip_mean', (cached-proprio_state)[:, GRIPS].mean(), 'legacy_invalid_coordinate_control',
        'Legacy statistical proxy only: action-z-score minus state-z-score. NOT a displacement and excluded from mechanistic interpretation')
    add('control.log_index', np.log1p(state['index']), 'control', 'Plan index phase control')
    add('control.motion_rms', float(f['motion8'][0]), 'control', 'Previous action-only coarse motion RMS')
    if state.get('previous') is not None:
        temporal = np.asarray(f['temporal_action_tokens'], float).reshape(8, 14)
        revision = cached-np.asarray(state['previous_action'], float)[8:16]
        vel_old = np.diff(cached, axis=0, prepend=cached[:1])
        add('control.temporal_velocity_cos', cosine(temporal, vel_old), 'control', 'Previous round temporal-world versus early motion time-difference cosine')
        add('control.world_revision_ratio', rms(temporal)/(rms(revision)+1e-6), 'control', 'Previous world/revision RMS ratio')
    return out, families, definitions


def counts(y, selected=None):
    if selected is None:selected=np.ones(len(y))
    return dict(n=float(selected.sum()), positive=float(selected@(y>0)), harmful=float(selected@(y<0)),
                ties=float(selected@(y==0)), net=float(selected@y))


def auc(y, score):
    p, n = score[y], score[~y]
    if not len(p) or not len(n):return None
    d=p[:, None]-n[None, :]
    return float(np.mean((d>0)+.5*(d==0)))


def concordance(y, score):
    mask=y[:, None]>y[None, :]
    if not mask.any():return None
    d=score[:, None]-score[None, :]
    return float(np.mean(((d>0)+.5*(d==0))[mask]))


def top_weights(score):
    k=max(1,int(np.ceil(len(score)/4)))
    threshold=np.sort(score)[-k]
    high, tied=score>threshold, score==threshold
    return high.astype(float)+tied*(k-high.sum())/tied.sum()


def screening(rows, families):
    results=[]
    for key in sorted(families):
        rr=[r for r in rows if key in r['features']]
        y=np.array([r['delta_sr'] for r in rr]);score=np.array([r['features'][key] for r in rr])
        value=concordance(y,score)
        direction=1 if value is None or value>=.5 else -1
        oriented=direction*score;selected=top_weights(oriented);extreme=y!=0
        classes={str(c):dict(n=int((y==c).sum()), median=float(np.median(score[y==c])) if (y==c).any() else None,
                            min=float(np.min(score[y==c])) if (y==c).any() else None,
                            max=float(np.max(score[y==c])) if (y==c).any() else None) for c in [-1,0,1]}
        best=dict(objective=0., threshold=None, direction=1, selected=counts(y,np.zeros(len(y))))
        # Transparent univariate rules only; minimum support three and a fixed
        # small action charge favor fewer interventions when net outcomes tie.
        for sign in [1,-1]:
            for threshold in np.unique(sign*score):
                pick=sign*score>=threshold
                if pick.sum()<3:continue
                objective=float(y[pick].sum()-.05*pick.sum())
                if objective>best['objective']:
                    best=dict(objective=objective,threshold=float(sign*threshold),direction=sign,selected=counts(y,pick.astype(float)))
        within_task=[]
        for task in sorted({r['task'] for r in rr}):
            keep=np.array([r['task']==task for r in rr])
            if len(set(y[keep]))<2:continue
            within_task.append(dict(task=task,counts=counts(y[keep]),positive_auc=auc(y[keep]>0,oriented[keep]),
                                    signed_concordance=concordance(y[keep],oriented[keep])))
        results.append(dict(feature=key,family=families[key],direction_chosen_on_all_data=direction,
                            support=counts(y),constant=bool(len(np.unique(score))==1),
                            signed_concordance=concordance(y,oriented),positive_auc=auc(y>0,oriented),
                            positive_harmful_auc=auc(y[extreme]>0,oriented[extreme]),top_quarter=counts(y,selected),
                            selected_state_weights=[dict(state_id=r['state_id'],weight=float(w)) for r,w in zip(rr,selected) if w>0],
                            best_exploratory_rule=best,class_raw_distribution=classes,within_task=within_task))
    return sorted(results,key=lambda r:r['signed_concordance'] if r['signed_concordance'] is not None else -1,reverse=True)


def comparisons(rows):
    specs={
        'mug_p6_same_task_same_phase':lambda r:r['task']=='hanging_mug' and r['scene'] in [8,9] and r['index']==6,
        'mug_new_harm_p32_vs_rescue_p6':lambda r:r['task']=='hanging_mug' and ((r['scene']==8 and r['index']==6) or (r['scene']==3 and r['index']==32)),
        'mug_first_plan_same_task_same_phase':lambda r:r['task']=='hanging_mug' and r['index']==0,
        'first_plan_all_tasks':lambda r:r['index']==0,
        'hand_same_scene_early_vs_late':lambda r:r['task']=='handover_block' and r['scene']==3 and r['index'] in [1,26,31,36],
    }
    return {name:[r for r in rows if predicate(r)] for name,predicate in specs.items()}


def short_id(r):
    return f"{r['task']}/{r['scene']}/p{r['index']}"


def markdown(result):
    c=result['counts'];lines=['# 真实第三步预算分叉：局部有符号几何（坐标修正后的探索）','',
        f"{int(c['n'])}个现有单plan配对，{int(c['positive'])}正、{int(c['harmful'])}害、{int(c['ties'])}平；{len(result['definitions'])}个有界读出。无新rollout，无GPU，无复杂拟合。",
        '所有标签都是开发数据。特征定义受到前轮标签启发；本轮符号和单变量阈值也在全数据选择，分数不是独立验证或部署SR。',
        '坐标修正：proprio先由state z-score反变换，再映射到action z-score；随后才与动作相减。错误版本代码/结果已归档superseded_state_action_coordinate_mix。legacy_mixed_coordinate控制只用于追溯旧统计代理，不能解释为位移。',
        '前25%遇同分时按均分权重报告期望命中，并非实际在线选择。history-only对照支持数少于42，不能直接把不同支持集的AUC当作增量比较。',
        '仅读取FEATURES；DIAGNOSTIC和完整后缀动作均未进入本分析。clean是第三去噪步的早期预测，不是完整最终动作。',
        'world97与world165来自不同层（7与29），它们的差同时包含层位置/状态差异，不能解释成隔离的世界因果效应。','',
        '|类别|特征|方向|支持正/害/平|正AUC|正害AUC|有序一致率|前25%正/害/平|','|---|---|---:|---|---:|---:|---:|---|']
    def fm(x):return 'NA' if x is None else f'{x:.3f}'
    used={}
    for r in result['screening']:
        family=r['family'];used[family]=used.get(family,0)+1
        if used[family]>(7 if family=='control' else 4):continue
        s=r['support'];q=r['top_quarter']
        lines.append(f"|{family}|{r['feature']}|{r['direction_chosen_on_all_data']}|{s['positive']:g}/{s['harmful']:g}/{s['ties']:g}|{fm(r['positive_auc'])}|{fm(r['positive_harmful_auc'])}|{fm(r['signed_concordance'])}|{q['positive']:g}/{q['harmful']:g}/{q['ties']:g}|")
    lines+=['','## 是否改变具体漏例和有害例','',
            '下面只展开已定义读出的前25%名单，不追加组合规则。即使补入旧漏例，也必须同时查看丢失的正例和新误选害例。','',
            '|特征|前25%含哪些正例|含哪些害例|漏掉哪些正例|','|---|---|---|---|']
    by_id={r['state_id']:r for r in result['rows']}
    for key in ['path.right.orthogonal_rms','grip.left.shape_along_velocity','world.right.cos_high',
                'control.grip_intent_mean','control.refresh_first2']:
        r=next(x for x in result['screening'] if x['feature']==key)
        chosen={x['state_id']:x['weight'] for x in r['selected_state_weights']}
        positive=[short_id(by_id[s])+f' (w={w:g})' for s,w in chosen.items() if by_id[s]['delta_sr']>0]
        harmful=[short_id(by_id[s])+f' (w={w:g})' for s,w in chosen.items() if by_id[s]['delta_sr']<0]
        missed=[short_id(row) for row in result['rows'] if row['delta_sr']>0 and row['state_id'] not in chosen]
        lines.append('|'+key+'|'+('；'.join(positive) or '无')+'|'+('；'.join(harmful) or '无')+'|'+('；'.join(missed) or '无')+'|')
    lines+=['','## 同任务同阶段和具体漏例','',
            '以下固定对照在见到本轮新数值之前定义；用于解释结构，不是新的确认集。mug p6是两场景同任务同phase，仍不排除观测和轨迹差异。']
    inspect=['path.right.orthogonal_rms','path.left.first2.along_shared',
             'grip.left.first2.along_intent','grip.left.shape_along_velocity',
             'grip.right.direction_flip_fraction','shape.arms.centered_rms',
             'world.right.cos_high','control.grip_intent_mean']
    for name,rows in result['comparisons'].items():
        lines+=['',f'### {name}','','|状态|标签|'+'|'.join(inspect)+'|','|---|---:|'+'|'.join(['---:']*len(inspect))+'|']
        for r in rows:lines.append('|'+short_id(r)+f"|{r['delta_sr']:+d}|"+'|'.join(fm(r['features'][key]) for key in inspect)+'|')
    lines+=['','所有特征定义、原始各状态数值、未入前列/常量候选、任务内排序以及事后阈值均保留在branch_geometry.json。',
            '对世界增量的判断必须同时比较branch_path/grip/shape和动作/时间对照，不能只看world族中被选中的最高分。','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--stats',type=Path,help='Override recorded normalization statistics path')
    p.add_argument('--wait',action='store_true',help='Wait for the collection completion marker before a single CPU run')
    args=p.parse_args()
    if args.wait:
        while not (args.root/'features/COMPLETE.json').exists():
            print('Waiting for complete branch FEATURES collection',flush=True)
            time.sleep(30)
    norm,normalization=coordinate_map(args.root,args.stats)
    labels=read(args.root/'LABELS.json')['rows'];states={r['state_id']:r for r in read(args.root/'STATES.json')['rows']}
    rows=[];families={};definitions={};missing=[]
    for label in labels:
        path=args.root/'features'/label['state_id']/'FEATURES.npz'
        if not path.exists():missing.append(label['state_id']);continue
        with np.load(path,allow_pickle=False) as saved:f={k:saved[k].copy() for k in saved}
        if 'branch_clean_delta_tokens' not in f:missing.append(label['state_id']);continue
        values,ff,dd=features(states[label['state_id']],f,norm)
        if not all(np.isfinite(v) for v in values.values()):raise ValueError(('nonfinite',label['state_id']))
        families.update(ff);definitions.update(dd)
        rows.append({k:label[k] for k in ['state_id','task','scene','group','index','delta_sr']}|{'features':values})
    if missing:raise SystemExit(f'Incomplete branch features ({len(rows)}/{len(labels)}); no partial ranking written. Missing: '+','.join(missing))
    y=np.array([r['delta_sr'] for r in rows]);ranked=screening(rows,families)
    result=dict(counts=counts(y),families=families,definitions=definitions,rows=rows,screening=ranked,comparisons=comparisons(rows),normalization=normalization,
                predictor_inputs='FEATURES.npz only; no DIAGNOSTIC or complete suffix actions',
                caveat='All data development only; readouts inspired by previous exploration, signs/thresholds selected on current data. No independent validation or deployment success claim.')
    out=args.root/'results';out.mkdir(exist_ok=True)
    (out/'branch_geometry.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (out/'branch_geometry.md').write_text(markdown(result))
    print(json.dumps(dict(counts=result['counts'],feature_count=len(definitions),top=ranked[:5]),indent=2),flush=True)


if __name__=='__main__':main()
