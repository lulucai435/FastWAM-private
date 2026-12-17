"""Explicit post-hoc scalar hypotheses, with the non-world denominator control.

Temporal signals are undefined at the first plan; do not replace absence with
a semantic zero and then compare against first-plan rescue labels.
"""
from pathlib import Path
import numpy as np
from rescue_common import ROOT, read, write, sha
from analyze import metrics


def cosine(a,b):
    return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10))


def scores(state,features):
    if state['previous'] is None:return None
    old=np.asarray(state['previous_action'])[8:16]
    revision=features['cached_clean8']-old
    temporal=features['temporal_action_tokens']
    rev=float(np.sqrt(np.mean(revision**2)))
    assert abs(rev-float(features['plan_revision'][0]))<1e-6
    world=float(features['temporal_action'][0])
    delta=float(features['world_raw'][4])
    return dict(inverse_revision=1./(rev+1e-6),
                temporal_world_strength=world,
                world_change=delta,
                world_over_revision=world/(rev+1e-6),
                world_change_over_revision=delta/(rev+1e-6),
                world_revision_alignment=cosine(temporal,revision),
                gripper_world_over_revision=float(np.sqrt(np.mean(temporal[:,[6,13]]**2)))/(float(np.sqrt(np.mean(revision[:,[6,13]]**2)))+1e-6),
                motion=float(features['motion8'][0]))


def main():
    states={x['state_id']:x for x in read(ROOT/'STATES.json')['rows']}
    rows=[]
    for row in read(ROOT/'LABELS.json')['rows']:
        state=states[row['state_id']]
        with np.load(ROOT/'features'/row['state_id']/'FEATURES.npz') as f:
            s=scores(state,f)
        if s is not None:rows.append(dict(**row,scores=s))
    y=np.array([r['delta_sr']>0 for r in rows]);groups=np.array([r['group'] for r in rows])
    result={k:metrics(y,np.array([r['scores'][k] for r in rows]),groups) for k in rows[0]['scores']}
    output=dict(post_hoc=True,rows=rows,metrics=result,
                caveat='Only two positive history-bearing states. Descriptive fit, not independent evidence. Compare world ratios against inverse revision alone.')
    write(ROOT/'results/CANDIDATES.json',output)
    lines=['# 追加探索：历史有效状态上的候选信号','',
           '这部分是在查看第一轮结果后提出的探索，不属于预先冻结的验证。仅14个有历史状态，2个正例。首plan没有上一段世界/动作，单独处理。','',
           '|候选（大值优先加算）|AUC|前4名救回数|', '|---|---:|---:|']
    for k,v in result.items():lines.append(f"|{k}|{v['auc']:.3f}|{v['top25_positive_expected']:.2f}|")
    lines+=['','必须保留inverse_revision这个无世界信息的对照。如果世界/修正比没有超过它，就不能将效果归因于世界信号。',
            '该样本上大的计划修正并不等于加算可救回。可能包含已经偏离可恢复轨迹的状态，也可能只是样本选择或阶段差异；尚不能确定机制。',
            '时间后续的新场景将用于检验冻结阈值；当前这些结果不能用来声称部署SR或速度改善。']
    (ROOT/'results/CANDIDATES_ZH.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
