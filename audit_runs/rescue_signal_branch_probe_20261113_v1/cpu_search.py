"""CPU-only search including the first actual 97/165 budget branch probe.

No inference, training rollout, manifest re-audit, or GPU imports. All scalar
selection is explicitly exploratory; grouped refits diagnose fragility, and do
not create an independent validation set after feature design on these data.
Branch predictors stop at the third denoising step, before the full suffix.
DIAG files are never loaded into online features. Actual high-minus-low complete
actions remain in the explicitly separate paired_oracle output only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent
LIVE = AUDITS / 'rescue_signal_search_20261113_v1'
DISCOVERY = AUDITS / 'world_action_signal_discovery_20261111_v1'
ARMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
SCOPES = {'all': np.arange(14), 'arms': ARMS, 'grip': [6, 13],
          'left': np.arange(7), 'right': np.arange(7, 14)}
EPS = 1e-12


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def structure(a):
    """Geometry independent of overall scale; normalized action coordinates."""
    a = np.asarray(a, float)
    e = a * a
    total = e.sum() + EPS
    joint, token = e.sum(0) / total, e.sum(1) / total
    sv = np.linalg.svd(a, compute_uv=False)
    return dict(rms=rms(a), grip_fraction=float(joint[[6, 13]].sum()),
                right_fraction=float(joint[7:].sum()), front_fraction=float(token[:4].sum()),
                max_joint_fraction=float(joint.max()), joint_hhi=float(joint @ joint),
                token_hhi=float(token @ token), rank1_fraction=float(sv[0] ** 2 / total),
                coherent_fraction=float(len(a) * np.sum(a.mean(0) ** 2) / total),
                adjacent_cos=float(np.mean([cosine(a[i], a[i+1]) for i in range(len(a)-1)])),
                grip_signed_mean=float(a[:, [6, 13]].mean()),
                grip_left_mean=float(a[:, 6].mean()), grip_right_mean=float(a[:, 13].mean()),
                left_joint_peak=int(np.argmax(joint[:6])), right_joint_peak=int(np.argmax(joint[7:13])))


def feature_values(state, f):
    out, families = {}, {}
    valid = state.get('previous') is not None
    def add(name, value, family):
        out[name] = float(value)
        families[name] = family
    def tensor(name, value, family):
        for key, value in structure(value).items():
            # Argmax joint id is categorical, retained only in raw geometry table.
            if key.endswith('_peak'): continue
            add(name + '.' + key, value, family)
    a = np.asarray(f['cached_clean8'], float)
    d = np.asarray(f['denoise_action_tokens'], float)
    t = np.asarray(f['temporal_action_tokens'], float)
    p = np.asarray(f['proprio'], float).reshape(1, 14)
    move = a - p
    vel = np.diff(a, axis=0, prepend=a[:1])
    revision = a - np.asarray(state['previous_action'], float)[8:16] if valid else np.full_like(a, np.nan)
    add('phase.log_index', np.log1p(state['index']), 'time')
    add('phase.first', state['index'] == 0, 'time')
    add('phase.early_le6', state['index'] <= 6, 'time')
    for name, data in [('move', move), ('velocity', vel)]: tensor(name, data, 'action')
    if valid: tensor('revision', revision, 'action')
    for name, data in [('denoise', d), ('temporal', t)]:
        if name == 'temporal' and not valid: continue
        tensor(name, data, 'world_geometry')
        for target, target_value in [('move', move), ('velocity', vel), ('revision', revision)]:
            if target == 'revision' and not valid: continue
            for scope, dims in SCOPES.items():
                add(f'{name}.cos_{target}_{scope}', cosine(data[:, dims], target_value[:, dims]), 'world_alignment')
            for half, sl in [('front', slice(0,4)), ('back', slice(4,8))]:
                add(f'{name}.cos_{target}_{half}', cosine(data[sl], target_value[sl]), 'world_alignment')
            norm = np.linalg.norm(target_value) + EPS
            add(f'{name}.along_{target}', np.sum(data * target_value) / norm, 'world_alignment')
            add(f'{name}.orthogonal_{target}', np.sqrt(max(0, np.sum(data**2) - (np.sum(data*target_value)/norm)**2)), 'world_alignment')
        joint_motion = np.sum(move**2, axis=0)
        add(name+'.moving_joint_overlap', cosine(np.sum(data**2,axis=0), joint_motion), 'world_conditioned')
        add(name+'.grip_closing_projection', np.sum(data[:,[6,13]] * np.minimum(move[:,[6,13]],0)), 'world_conditioned')
        add(name+'.grip_opening_projection', np.sum(data[:,[6,13]] * np.maximum(move[:,[6,13]],0)), 'world_conditioned')
    if valid:
        add('world.denoise_temporal_cos', cosine(d,t), 'world_alignment')
        add('action.move_revision_cos', cosine(move,revision), 'action')
    add('action.grip_position_mean', p[0,[6,13]].mean(), 'action')
    add('action.grip_position_min', p[0,[6,13]].min(), 'action')
    for key in ['motion8', 'cached_convergence', 'plan_revision', 'previous_motion']:
        if key in ['plan_revision','previous_motion'] and not valid: continue
        for j, value in enumerate(f[key]): add(f'action.{key}_{j}', value, 'action')
    for key in ['denoise_action','temporal_action','world_reliance','world_raw','world_action_ratio']:
        for j, value in enumerate(f[key]):
            if not valid and (key in ['temporal_action','world_action_ratio'] or (key == 'world_raw' and j%3!=0)):continue
            add(f'world_scalar.{key}_{j}', value, 'world_scalar')
    for j in [0,3,6]:
        add(f'world.layer{j//3}_norm', f['world_raw'][j], 'world_conditioned')
        if valid:
            change = float(f['world_raw'][j+1])
            add(f'world.layer{j//3}_change_x_motion', change*rms(move), 'world_conditioned')
            add(f'world.layer{j//3}_change_x_grip', change*rms(move[:,[6,13]]), 'world_conditioned')
    if valid:
        embed, delta = f['world_embedding'], f['world_embedding_delta']
        add('world.embedding_delta_cos_current', cosine(delta,embed), 'world_conditioned')
        add('world.embedding_delta_rms', rms(delta), 'world_conditioned')
        add('world.embedding_delta_rms_x_motion', rms(delta)*rms(move), 'world_conditioned')
        # The historical ratio is retained as a reference, not the main search.
        add('old_ratio.inverse_revision', 1/(rms(revision)+1e-6), 'old_ratio_control')
        add('old_ratio.world_over_revision', rms(t)/(rms(revision)+1e-6), 'old_ratio_control')
    # New collector output is discovered without importing the GPU probe. Keep
    # scalar families separate and avoid an unrestricted tensor cross-product.
    for key,value in sorted(f.items()):
        if not key.startswith('budget_') or np.asarray(value).size!=1:continue
        if not valid and 'revision' in key:continue
        family=('budget_schedule' if key.startswith('budget_schedule') else
                'budget_world' if 'world' in key else 'budget_refresh')
        add(key,np.asarray(value).reshape(-1)[0],family)
    for key,family in [('budget_refresh_action_tokens','budget_refresh'),
                       ('budget_world_action_tokens','budget_world'),
                       ('budget_schedule_delta_action_tokens','budget_schedule')]:
        if key not in f:continue
        value=np.asarray(f[key],float).reshape(-1,14)[:8]
        geometry=structure(value)
        for metric in ['max_joint_fraction','joint_hhi','grip_fraction','right_fraction','front_fraction','coherent_fraction']:
            add(key+'.'+metric,geometry[metric],family)
        add(key+'.cos_velocity',cosine(value,vel),family)
    # The collector saves branch predictors separately from full-suffix DIAG.
    # Both third-step branch clean/latent differences are causal candidates;
    # neither is the completed 97/165 action. Do not manufacture differences
    # from high_clean/low_clean arrays or expand all joint/token coordinates.
    for key,value in sorted(f.items()):
        if not key.startswith('branch_'):continue
        if any(tag in key.lower() for tag in ['diag','oracle','label','full_suffix']):continue
        if not valid and 'revision' in key:continue
        family='branch_world' if 'world' in key.lower() else 'branch_delta'
        value=np.asarray(value)
        if value.size==1:
            add(key,value.reshape(-1)[0],family)
            continue
        if not any(tag in key.lower() for tag in ['delta','correction']):continue
        if value.ndim<2 or value.shape[-1]!=14 or value.shape[-2] not in (8,32):continue
        # A single state/batch only; do not merge layers or branches as tokens.
        if int(np.prod(value.shape[:-2]))!=1:continue
        value=value.reshape(-1,14)[:8].astype(float)
        geometry=structure(value)
        for metric in ['rms','max_joint_fraction','grip_fraction','right_fraction','front_fraction','coherent_fraction']:
            add(key+'.'+metric,geometry[metric],family)
        add(key+'.first2_fraction',np.sum(value[:2]**2)/(np.sum(value**2)+EPS),family)
    return out, families


def auc(y, score):
    p, n = score[y], score[~y]
    if not len(p) or not len(n): return None
    d = p[:,None]-n[None,:]
    return float(np.mean((d>0)+.5*(d==0)))


def concordance(y, score):
    mask = y[:,None] > y[None,:]
    d = score[:,None]-score[None,:]
    return float(np.mean(((d>0)+.5*(d==0))[mask])) if mask.any() else None


def selection(y, selected):
    return {'n': float(selected.sum()), 'positive': float(selected@(y>0)),
            'harmful': float(selected@(y<0)), 'ties': float(selected@(y==0)),
            'net': float(selected@y)}


def metrics(y, score):
    k = max(1, int(np.ceil(len(y)/4)))
    threshold = np.sort(score)[-k]
    above, ties = score>threshold, score==threshold
    selected = above.astype(float) + ties * (k-above.sum())/max(1,ties.sum())
    extreme = y!=0
    return {'n': len(y), 'positive': int((y>0).sum()), 'harmful': int((y<0).sum()),
            'ties': int((y==0).sum()), 'positive_auc': auc(y>0,score),
            'positive_vs_harmful_auc': auc(y[extreme]>0,score[extreme]),
            'signed_concordance': concordance(y,score), 'top_quarter': selection(y,selected)}


def best_rule(x, y, names, minimum=3):
    best = {'objective': 0., 'feature': None, 'threshold': None, 'direction': 1}
    bestkey = (0.,0,0)
    for j,name in enumerate(names):
        for direction in (1,-1):
            scores = direction*x[:,j]
            for threshold in np.unique(scores[np.isfinite(scores)]):
                chosen = np.isfinite(scores)&(scores>=threshold)
                if chosen.sum()<minimum: continue
                key=(float(y[chosen].sum()-.05*chosen.sum()),-int((y[chosen]<0).sum()),-int(chosen.sum()))
                if key>bestkey:
                    bestkey=key
                    best=dict(objective=key[0], feature=name,threshold=float(direction*threshold),direction=direction,
                              selected=selection(y,chosen.astype(float)))
    return best


def apply_rule(rule, x, names):
    if rule['feature'] is None: return np.zeros(len(x),float)
    values=x[:,names.index(rule['feature'])]
    return (np.isfinite(values)&(rule['direction']*values>=rule['direction']*rule['threshold'])).astype(float)


def scalar_search(rows, names, x, y, families):
    groups=np.array([r['group'] for r in rows]);result=[]
    for j,name in enumerate(names):
        valid=np.isfinite(x[:,j]);yy=y[valid];scores=x[valid,j]
        if len(yy)<5 or not (yy>0).any() or len(np.unique(scores))<2: continue
        c=concordance(yy,scores);direction=1 if c is None or c>=.5 else -1
        scores*=direction
        rule=best_rule(x[:,j:j+1],y,[name])
        group_scores=[]
        for group in sorted(set(groups[valid])):
            keep=groups[valid]==group
            value=concordance(yy[keep],scores[keep])
            if value is not None:group_scores.append({'group':group,'concordance':value,'n':int(keep.sum())})
        distributions={str(label):dict(n=int((yy==label).sum()),values=scores[yy==label].tolist(),
                       median=float(np.median(scores[yy==label])) if (yy==label).any() else None) for label in [-1,0,1]}
        result.append(dict(feature=name,family=families[name],direction=direction,metrics=metrics(yy,scores),
                           selected_on_full_data_rule=rule,class_distribution=distributions,within_scene=group_scores))
    return sorted(result,key=lambda r: r['metrics']['signed_concordance'],reverse=True)


def ridge_predictions(x,y,groups,folds,alpha=10.):
    score=np.empty(len(y)); logs=[]
    for fold in sorted(set(folds)):
        train=folds!=fold;test=~train
        xt=x[train].copy();xs=x[test].copy()
        median=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in xt.T])
        xt=np.where(np.isfinite(xt),xt,median);xs=np.where(np.isfinite(xs),xs,median)
        w=np.array([1/(groups[train]==g).sum() for g in groups[train]]);w*=len(w)/w.sum()
        mu=np.average(xt,axis=0,weights=w);sd=np.sqrt(np.average((xt-mu)**2,axis=0,weights=w));sd[sd<1e-8]=1
        z=np.clip((xt-mu)/sd,-10,10)/np.sqrt(x.shape[1]);zs=np.clip((xs-mu)/sd,-10,10)/np.sqrt(x.shape[1])
        center=np.average(y[train],weights=w);zw=z*np.sqrt(w[:,None])
        coef=np.linalg.solve(zw@zw.T+alpha*np.eye(len(zw)),(y[train]-center)*np.sqrt(w))
        score[test]=center+zs@zw.T@coef
        logs.append(dict(held_out=fold,n=int(test.sum()),positive=int((y[test]>0).sum()),harmful=int((y[test]<0).sum())))
    return score,logs


def grouped(rows,names,x,y,families):
    groups=np.array([r['group'] for r in rows]);tasks=np.array([r['task'] for r in rows])
    family_sets={f:[f] for f in sorted(set(families.values()))}
    family_sets.update(time_action=['time','action'],time_action_world_geometry=['time','action','world_geometry'],
                       time_action_world_alignment=['time','action','world_alignment'],
                       time_action_world_conditioned=['time','action','world_conditioned'])
    results={}
    for family,allowed in family_sets.items():
        cols=[j for j,n in enumerate(names) if families[n] in allowed]
        if not cols:continue
        keep=np.isfinite(x[:,cols]).any(1)
        xn=x[keep][:,cols];yy=y[keep];gg=groups[keep];tt=tasks[keep]
        nn=[names[j] for j in cols];result={}
        if keep.sum()<8 or len(set(gg))<2 or len(set(tt))<2:continue
        for split,folds in [('scene',gg),('task',tt)]:
            pred,logs=ridge_predictions(xn,yy,gg,folds)
            chosen=np.zeros(len(yy));rules=[]
            for fold in sorted(set(folds)):
                train=folds!=fold;test=~train
                rule=best_rule(xn[train],yy[train],nn)
                chosen[test]=apply_rule(rule,xn[test],nn)
                rules.append(dict(held_out=fold,rule=rule,test_selection=selection(yy[test],chosen[test])))
            result[split]=dict(ridge=metrics(yy,pred),ridge_predictions=pred.tolist(),
                               nested_stump=selection(yy,chosen),nested_rules=rules,folds=logs)
        results[family]=dict(dimensions=len(cols),feature_names=nn,state_ids=[r['state_id'] for r,k in zip(rows,keep) if k],**result)
    return results


def discovery_geometry(root):
    """Diagnostic action-disagreement geometry, kept separate from signed SR labels."""
    cohort=read(root/'COHORT.json')['rows'];records=[];previous={}
    for row in sorted(cohort,key=lambda r:(r['episode'],r['plan_index'])):
        folder=root/'collection'/row['task']/f"{row['scene_id']:04d}"/f"{row['plan_index']:04d}"
        if not (folder/'FEATURES.npz').exists() or not (folder/'ACTIONS.npz').exists():continue
        with np.load(folder/'FEATURES.npz') as saved:f={k:saved[k].copy() for k in saved}
        with np.load(folder/'ACTIONS.npz') as saved:a={k:saved[k].copy() for k in saved}
        correction=a['action165'][:8]-a['action97'][:8]
        rec=dict(task=row['task'],group=row['episode'],index=row['plan_index'],correction_rms=rms(correction),geometry={})
        for name,key in [('denoise','denoise_action_tokens'),('temporal','temporal_action_tokens')]:
            if name=='temporal' and row['plan_index']==0:continue
            token=f[key];rec[name+'_correction_cos']=cosine(token,correction)
            for scope,cols in SCOPES.items():rec[name+'_correction_'+scope+'_cos']=cosine(token[:,cols],correction[:,cols])
            for k,v in structure(token).items():rec['geometry'][name+'.'+k]=v
        if row['episode'] in previous:
            rev=f['cached_clean8']-previous[row['episode']][8:16]
            rec['revision_correction_cos']=cosine(rev,correction)
            rec['temporal_revision_cos']=cosine(f['temporal_action_tokens'],rev)
        previous[row['episode']]=a['action165']
        records.append(rec)
    metrics_out={}
    keys=sorted(set().union(*(r.keys() for r in records))-{'task','group','index','geometry'})
    for key in keys:
        vals=np.array([r[key] for r in records if key in r]);bygroup=[]
        for g in sorted({r['group'] for r in records}):
            vv=[r[key] for r in records if r['group']==g and key in r]
            if vv:bygroup.append(dict(group=g,n=len(vv),mean=float(np.mean(vv)),median=float(np.median(vv))))
        metrics_out[key]=dict(n=len(vals),mean=float(vals.mean()),median=float(np.median(vals)),
                             positive_fraction=float(np.mean(vals>0)),groups=bygroup)
    return dict(n=len(records),episodes=len({r['group'] for r in records}),metrics=metrics_out,rows=records,
                caveat='Separate 165-trajectory action-disagreement proxy, never pooled with paired +1/0/-1 rollout targets.')


def paired_oracle(labels, states, raw_features):
    """Actual 165-97 action differences: outcomes, never predictor columns."""
    episodes={};records=[]
    for label in labels:
        for key in ['low_file','high_file']:
            path=label[key]
            if path not in episodes:episodes[path]=read(path)
        lo=episodes[label['low_file']]['plans'][label['index']]
        hi=episodes[label['high_file']]['plans'][label['index']]
        assert lo['input_sha256']==hi['input_sha256']
        low=np.asarray(lo['action'],float).reshape(-1,14)[:8]
        high=np.asarray(hi['action'],float).reshape(-1,14)[:8]
        correction=high-low
        values={'correction.'+k:v for k,v in structure(correction).items()}
        for scope,cols in SCOPES.items():values['correction.'+scope+'_rms']=rms(correction[:,cols])
        f=raw_features.get(label['state_id']);state=states[label['state_id']]
        if f is not None:
            vectors={'denoise':f['denoise_action_tokens'],
                     'early_move':f['cached_clean8']-f['proprio'].reshape(1,14)}
            if state.get('previous') is not None:
                vectors['temporal']=f['temporal_action_tokens']
                vectors['revision']=f['cached_clean8']-np.asarray(state['previous_action'])[8:16]
            for name,vec in vectors.items():
                for scope,cols in SCOPES.items():values[name+'.correction_cos_'+scope]=cosine(vec[:,cols],correction[:,cols])
        records.append({k:label[k] for k in ['state_id','task','scene','group','index','delta_sr']}|{'oracle':values})
    names=sorted(set().union(*(r['oracle'].keys() for r in records)))
    summaries={}
    for name in names:
        summaries[name]={}
        for target in [-1,0,1]:
            values=[r['oracle'][name] for r in records if r['delta_sr']==target and name in r['oracle']]
            summaries[name][str(target)]=dict(n=len(values),values=values,median=float(np.median(values)) if values else None,
                                               mean=float(np.mean(values)) if values else None)
    return dict(rows=records,class_summaries=summaries,
                caveat='Actual high-minus-low action is an oracle outcome, unavailable online. Excluded from every feature matrix and candidate ranking.')


def report(result):
    lines=['# 真实预算首次分叉的CPU几何探索（全部是开发数据）','',
           f"载入 {result['counts']['n']} 单plan配对：{result['counts']['positive']} 正、{result['counts']['harmful']} 害、{result['counts']['ties']} 平。候选 {len(result['feature_names'])} 个；缺特征 {len(result['missing_features'])} 条。",
           '目标直接用 paired delta_sr ∈ {-1,0,+1}。只读已保存特征；没有GPU推理。首plan缺历史的值为缺失，不用0伪装世界未变化。',
           'branch_特征来自实际97/165分支第三次去噪的早期clean/latent变化，未使用完整后缀；DIAG不进入在线特征。delta/correction动作数组只取执行前8 token，每数组7项统计。',
           '所有标量符号、阈值均在当前探索集选择。组留出只检查稳定性，不能称作独立验证；没有部署SR结论。',
           'token/关节能量使用模型动作坐标；夹爪与转角单位不同，集中比例是模型几何量，不是物理能量。','',
           '|类别|候选|方向|支持|正/害|有序一致率|正对害AUC|前25% 正/害/净|','|---|---|---:|---:|---:|---:|---:|---:|']
    seen=Counter()
    for r in result['scalar_search']:
        if seen[r['family']]>=3:continue
        seen[r['family']]+=1;m=r['metrics'];q=m['top_quarter'];ah=m['positive_vs_harmful_auc']
        lines.append(f"|{r['family']}|{r['feature']}|{r['direction']}|{m['n']}|{m['positive']}/{m['harmful']}|{m['signed_concordance']:.3f}|{ah if ah is not None else 'NA'}|{q['positive']:.1f}/{q['harmful']:.1f}/{q['net']:.1f}|")
    lines+=['','|固定特征族 ridge|维数|留场景 正AUC/正害AUC/净top25|留任务 正AUC/正害AUC/净top25|nested stump 场景净/任务净|','|---|---:|---|---|---|']
    def fm(x):return 'NA' if x is None else f'{x:.3f}'
    for name,r in result['grouped'].items():
        chunks=[]
        for split in ['scene','task']:
            m=r[split]['ridge'];chunks.append(f"{fm(m['positive_auc'])}/{fm(m['positive_vs_harmful_auc'])}/{m['top_quarter']['net']:.1f}")
        lines.append(f"|{name}|{r['dimensions']}|{chunks[0]}|{chunks[1]}|{r['scene']['nested_stump']['net']:.1f}/{r['task']['nested_stump']['net']:.1f}|")
    lines+=['','## 正负样本逐项对照','', '|state|delta|plan|denoise grip share|denoise right share|denoise cos move|temporal cos revision|','|---|---:|---:|---:|---:|---:|---:|']
    for row in result['rows']:
        if row['delta_sr']==0:continue
        f=row['features'];vals=[f.get(k) for k in ['denoise.grip_fraction','denoise.right_fraction','denoise.cos_move_all','temporal.cos_revision_all']]
        lines.append(f"|{row['state_id']}|{row['delta_sr']}|{row['index']}|"+'|'.join(fm(v) for v in vals)+'|')
    lines+=['','## 已有discovery动作差异诊断','',
            '该批只提供动作差异几何，不提供加算救回标签；没有并入真实配对目标。','',
            '|投影与165−97方向|状态数|平均cos|中位cos|同向比例|','|---|---:|---:|---:|---:|']
    for key,r in result['discovery']['metrics'].items():
        if key.endswith('_correction_cos'):
            lines.append(f"|{key}|{r['n']}|{r['mean']:.3f}|{r['median']:.3f}|{r['positive_fraction']:.3f}|")
    lines+=['','## 真实配对动作差异（oracle，不是在线特征）','',
            '|指标|正例中位数(n)|害例中位数(n)|平例中位数(n)|','|---|---:|---:|---:|']
    for key in ['correction.rms','correction.grip_fraction','correction.max_joint_fraction','correction.front_fraction',
                'denoise.correction_cos_all','temporal.correction_cos_all','revision.correction_cos_all']:
        r=result['paired_oracle']['class_summaries'][key]
        cells=[f"{fm(r[str(t)]['median'])} ({r[str(t)]['n']})" for t in [1,-1,0]]
        lines.append('|'+key+'|'+'|'.join(cells)+'|')
    lines+=['','保留所有成功和失败候选于 cpu_results.json；完整数值于 cpu_features.csv。小样本候选搜索存在强选择偏差，尤其历史有效正例只有少数，任务与成功基线明显混杂。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--fallback',type=Path,default=LIVE);parser.add_argument('--discovery',type=Path,default=DISCOVERY)
    args=parser.parse_args();out=args.root/'results';out.mkdir(parents=True,exist_ok=True)
    data_root=args.root if (args.root/'LABELS.json').exists() else args.fallback
    states={r['state_id']:r for r in read(data_root/'STATES.json')['rows']}
    labels=read(data_root/'LABELS.json')['rows'];rows=[];missing=[];families={};raw_features={}
    for label in labels:
        state=states[label['state_id']]
        path=next((p/'features'/label['state_id']/'FEATURES.npz' for p in [args.root,args.fallback] if (p/'features'/label['state_id']/'FEATURES.npz').exists()),None)
        if path is None:missing.append(label['state_id']);continue
        with np.load(path,allow_pickle=False) as saved:f={k:saved[k].copy() for k in saved}
        if 'proprio' not in f:
            with np.load(state['current']['path'],allow_pickle=False) as inp:f['proprio']=inp['proprio'].copy().reshape(-1)
        raw_features[label['state_id']]=f
        features,ff=feature_values(state,f);families.update(ff)
        rows.append(dict(**label,features=features,features_source=str(path),history_valid=state.get('previous') is not None))
    names=sorted(families);x=np.array([[r['features'].get(n,np.nan) for n in names] for r in rows]);y=np.array([r['delta_sr'] for r in rows])
    scalars=scalar_search(rows,names,x,y,families)
    subsets={}
    for name,keep in [('history_only',np.array([r['history_valid'] for r in rows])),('mug_only',np.array([r['task']=='hanging_mug' for r in rows])),('first_plan',np.array([r['index']==0 for r in rows]))]:
        rr=[r for r,k in zip(rows,keep) if k]
        subsets[name]=dict(counts=metrics(y[keep],np.zeros(keep.sum())),scalar_search=scalar_search(rr,names,x[keep],y[keep],families))
    result=dict(data_root=str(data_root),counts=metrics(y,np.zeros(len(y))),missing_features=missing,feature_names=names,
                rows=rows,families=families,scalar_search=scalars,grouped=grouped(rows,names,x,y,families),subsets=subsets,
                discovery=discovery_geometry(args.discovery),paired_oracle=paired_oracle(labels,states,raw_features),
                caveat='Exploratory feature/sign/threshold selection on all available data; grouped diagnostics are not independent validation. No deployment SR claim.')
    dump(out/'cpu_results.json',result)
    with (out/'cpu_features.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['state_id','task','scene','index','delta_sr']+names)
        for r in rows:writer.writerow([r[k] for k in ['state_id','task','scene','index','delta_sr']]+[r['features'].get(n,'') for n in names])
    (out/'cpu_report_zh.md').write_text(report(result))
    print(json.dumps(dict(counts=result['counts'],features=len(names),missing=missing,top=[{k:r[k] for k in ['feature','family','direction','metrics']} for r in scalars[:12]]),indent=2))


if __name__=='__main__':main()
