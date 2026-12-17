"""Prespecified inverse-risk expansion on the remaining late61 development states.

Reads FEATURES.npz, METADATA.json and completion receipts only. In particular,
DIAGNOSTICS.npz is never opened: complete action outputs are continuation gates,
not inputs to the signal or its ranking. Float32 native feature arrays are
aggregated in float64 for the fixed first8/first2 RMS comparisons.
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
SCOPES = (('first8', 8), ('first2', 2))
COUNTS = dict(actual_common_prefix_calls=33, actual_probe_calls=28,
              actual_low_continuation_calls=36, actual_high_restore_calls=132,
              actual_reference_low_calls=64, actual_reference_high_calls=132,
              actual_total_calls=425)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array(features, key, shape):
    value = np.asarray(features[key], dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError((key, value.shape, shape, 'shape or nonfinite'))
    return value


def rms(value):
    return float(np.sqrt(np.mean(value * value)))


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(count=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()), values=a.tolist())


def analyze_state(label, folder):
    metadata = read(folder / 'METADATA.json')
    receipt = read(folder / 'COMPLETE.json')
    for key, value in COUNTS.items():
        if receipt[key] != value:
            raise ValueError((key, receipt[key], value))
    for key in ('low_continuation_exact', 'high_restore_exact', 'input_unchanged'):
        if receipt[key] is not True:
            raise ValueError((key, receipt[key]))
    if receipt['low_max_abs'] != 0 or receipt['high_max_abs'] != 0:
        raise ValueError('Full continuation gates are not exact')
    for name, digest in [('FEATURES.npz', 'features_sha256'), ('METADATA.json', 'metadata_sha256')]:
        if sha(folder / name) != receipt[digest]:
            raise ValueError(('Receipt hash mismatch', name))
    # Never open the DIAGNOSTICS artifact, even to verify its hash. Only the
    # collector's independently recorded exact-continuation gates are consumed.
    for key, expected in [('actual_extra_postblock_calls', 28), ('decision_total', 61),
                          ('counterfactual_fresh', 0), ('decision_step_zero_based', 6),
                          ('primary_scope', 'first8'), ('secondary_scope', 'first2')]:
        if metadata[key] != expected:
            raise ValueError((key, metadata[key], expected))
    if len(metadata['fresh_layers']) != 22 or len(set(metadata['fresh_layers'])) != 22:
        raise ValueError('Expected exactly 22 unique refreshed layers')
    with np.load(folder / 'FEATURES.npz', allow_pickle=False) as archive:
        features = {k: archive[k] for k in archive.files}
    names = ('clean_refreshed', 'clean_cached', 'correction_tokens', 'step6_input',
             'prediction_refreshed', 'prediction_cached', 'latents_refreshed',
             'latents_cached', 'native_scheduler_step_delta')
    f = {k: array(features, k, (32, 14)) for k in names}
    sigma = float(array(features, 'sigma', ()))
    scheduler_delta = float(array(features, 'scheduler_delta', ()))
    if not 0 < sigma <= 1:
        raise ValueError(('sigma', sigma))
    as32 = lambda key: f[key].astype(np.float32)
    expected = {
        'clean_refreshed': as32('step6_input') - np.float32(sigma) * as32('prediction_refreshed'),
        'clean_cached': as32('step6_input') - np.float32(sigma) * as32('prediction_cached'),
        'correction_tokens': as32('clean_refreshed') - as32('clean_cached'),
        'native_scheduler_step_delta': as32('latents_refreshed') - as32('latents_cached'),
    }
    for key, value in expected.items():
        if not np.array_equal(f[key], value.astype(np.float64)):
            raise ValueError((key, 'native feature formula mismatch', float(np.abs(f[key]-value).max())))
    correction = f['correction_tokens']
    native_delta = f['native_scheduler_step_delta']
    basic = {k: label[k] for k in ('state_id', 'task', 'scene', 'group', 'index', 'delta_sr')}
    rows = []
    for scope, length in SCOPES:
        rows.append(dict(**basic, scope=scope, refresh_rms=rms(correction[:length]),
                         native_scheduler_delta_rms_diagnostic=rms(native_delta[:length]),
                         native_correction_nonzero_fraction=float(np.mean(correction[:length] != 0)),
                         low_continuation_exact=True, high_restore_exact=True))
    token_energy = np.mean(correction[:8]**2, axis=1)
    energy_sum = float(token_energy.sum())
    token_description = dict(first8_token_mean_squared_correction=token_energy.tolist(),
                             first8_token_rms=np.sqrt(token_energy).tolist(),
                             first8_token_energy_share=(token_energy/energy_sum).tolist() if energy_sum else [0.]*8)
    return dict(**basic, short_name=f"{label['task']}/{label['scene']}/p{label['index']}",
                metadata=metadata, rows=rows, token_description=token_description,
                diagnostics=dict(sigma=sigma, scheduler_delta=scheduler_delta,
                    feature_formulas_exact=True, full_suffix_artifact_read=False,
                    feature_sha256=receipt['features_sha256'],
                    metadata_sha256=receipt['metadata_sha256']),
                verification=dict(counts={k:receipt[k] for k in COUNTS},
                    low_continuation_exact=True,high_restore_exact=True,input_unchanged=True,
                    low_max_abs=receipt['low_max_abs'],high_max_abs=receipt['high_max_abs'],
                    timings_ms=receipt['timings_ms']))


def sliced_summary(states):
    slices = []
    for name, subset in [('all_remaining', states),
                         ('plan0', [s for s in states if s['index']==0]),
                         ('later_plans', [s for s in states if s['index']>0])]:
        summary=dict(name=name, states=len(subset),
            label_counts={str(v):sum(s['delta_sr']==v for s in subset) for v in (1,0,-1)},
            state_ids=[s['state_id'] for s in subset], rankings=[], outcome_summary=[], comparisons=[])
        for scope,_ in SCOPES:
            rows=[r for s in subset for r in s['rows'] if r['scope']==scope]
            ranked=[]
            for row in sorted(rows,key=lambda r:(r['refresh_rms'],r['state_id'])):
                lower=sum(r['refresh_rms']<row['refresh_rms'] for r in rows)
                equal=sum(r['refresh_rms']==row['refresh_rms'] for r in rows)
                ranked.append(dict(row, ascending_rank=1+lower+(equal-1)/2))
            summary['rankings'].append(dict(scope=scope,rows=ranked))
            for label in (1,0,-1):
                chosen=[r for r in rows if r['delta_sr']==label]
                if chosen:
                    summary['outcome_summary'].append(dict(scope=scope,delta_sr=label,
                        state_ids=[r['state_id'] for r in chosen],**describe([r['refresh_rms'] for r in chosen])))
            positives=[r for r in rows if r['delta_sr']==1]
            for target_label,comparison in [(-1,'rescue_lower_than_harm'),(0,'rescue_lower_than_tie')]:
                others=[r for r in rows if r['delta_sr']==target_label]
                pairs=[]
                for positive in positives:
                    for other in others:
                        a,b=positive['refresh_rms'],other['refresh_rms']
                        relation='rescue_lower' if a<b else 'rescue_higher' if a>b else 'equal'
                        pairs.append(dict(rescue_state=positive['state_id'],other_state=other['state_id'],
                            rescue_rms=a,other_rms=b,relation=relation))
                summary['comparisons'].append(dict(scope=scope,comparison=comparison,pair_count=len(pairs),
                    rescue_lower=sum(p['relation']=='rescue_lower' for p in pairs),
                    rescue_higher=sum(p['relation']=='rescue_higher' for p in pairs),
                    equal=sum(p['relation']=='equal' for p in pairs),pairs=pairs,
                    interpretation='Shared-state descriptive ordering, not independent trials; zero pairs means no evaluable contrast'))
        slices.append(summary)
    return slices


def report(result):
    fmt=lambda v:f'{v:.6g}'
    lines=['# 第九轮：剩余开发状态上的晚时刻反向风险假设扩展','',
           f"本轮只包含此前未测 late61 特征的 {len(result['states'])} 个剩余配对状态，原第八轮 12 个状态不进入本轮排序或指标。它是开发集保留状态的扩展，不是独立、未筛选的线上验证。",
           '固定主信号仍为低预算累计 61 次 fresh 后，step 6 的真实 22 层刷新相对全缓存反事实的前 8 个动作 clean-estimate 差值 RMS。前 2 个动作仅作预定辅助范围；native scheduler 差仍只作诊断。',
           '本轮预先指定新的反向风险假设：救回状态的 RMS 低于有害状态；另外单列救回是否低于无变化状态。它承接第八轮观察到的反向线索，不能把第八轮翻转符号后重新记作成功。没有拟合阈值，也没有据本轮结果选择范围或方向。',
           '两种输出使用同一个 step 6 输入、sigma、刷新前缓存。该信号是当前世界条件下的总刷新修正，不隔离世界贡献，幅度本身也不说明动作变化有益还是有害。','',
           '## 预定分层与已有标签','',
           '|分层|状态数|救回|有害|无变化|','|---|---:|---:|---:|---:|']
    for sl in result['slices']:
        counts=sl['label_counts'];lines.append(f"|{sl['name']}|{sl['states']}|{counts['1']}|{counts['-1']}|{counts['0']}|")
    lines += ['', '全 30 个剩余状态原定为 5 救回、1 有害、24 无变化；plan0 的 10 个状态为 5/1/4；其余 20 个后续 plan 均无变化。全体和 plan0 同时呈现，后续 plan 单独描述，避免把阶段分布当作信号效果。','',
              '## 全部新测状态','',
              '|状态|已有标签|前 8 RMS（主）|前 2 RMS（辅助）|scheduler 差 RMS（前 8，仅诊断）|',
              '|---|---:|---:|---:|---:|']
    for s in result['states']:
        rows={r['scope']:r for r in s['rows']};a,b=rows['first8'],rows['first2']
        lines.append(f"|{s['short_name']}|{s['delta_sr']:+d}|{fmt(a['refresh_rms'])}|{fmt(b['refresh_rms'])}|{fmt(a['native_scheduler_delta_rms_diagnostic'])}|")
    lines += ['', '## 预定方向的描述性比较','',
              '|分层|范围|比较|救回更低|救回更高|相同|共享状态的比较数|',
              '|---|---|---|---:|---:|---:|---:|']
    for sl in result['slices']:
        for c in sl['comparisons']:
            lines.append(f"|{sl['name']}|{c['scope']}|{c['comparison']}|{c['rescue_lower']}|{c['rescue_higher']}|{c['equal']}|{c['pair_count']}|")
    lines += ['', '比较数重复使用同一批状态，不是独立样本数。只有一个新有害状态，因此救回—有害的五次比较共享同一对照；零比较数表示该分层没有相应标签，不能解释为成功或失败。无变化状态的重叠关系另列，低 RMS 不自动等于需要升级。','',
              '## 各分层标签分布','',
              '|分层|范围|已有标签|状态数|均值|中位|最小/最大|','|---|---|---:|---:|---:|---:|---|']
    for sl in result['slices']:
        for a in sl['outcome_summary']:
            lines.append(f"|{sl['name']}|{a['scope']}|{a['delta_sr']:+d}|{a['count']}|{fmt(a['mean'])}|{fmt(a['median'])}|{fmt(a['minimum'])}/{fmt(a['maximum'])}|")
    lines += ['', '## 实现检查与预算口径','',
              f"低路径续跑和 common33 恢复后的高路径均逐元素一致，分别 {result['verification_summary']['low_exact']}/{len(result['states'])} 和 {result['verification_summary']['high_exact']}/{len(result['states'])}；输入未改变，特征公式检查通过。只读取续跑的标量回执，不读取包含完整输出的 DIAGNOSTICS.npz。",
              '每状态离线核对 fresh 为 33 公共前缀 + 28 到决策点 + 36 低续跑 + 132 高恢复 + 64 独立低参考 + 132 独立高参考 = 425。参考后缀仅用于一致性核对，绝不进入特征。',
              '部署该结构时，不升级共 97 次；升级从 common33 恢复原高路径，总计 193 次。平均 fresh 为 97+96q，q<70.83% 时低于固定 165；缓存加法、head 和状态保存的开销仍需测量，不能把 fresh 数直接叫实测加速比。','',
              '## 解释边界','',
              '本轮的 5 个救回来自 click_alarmclock、place_burger_fries、put_bottles_dustbin、stack_blocks_three，唯一有害例是 hanging_mug scene0 plan0。即使按 plan0 分层，任务差异仍未消除；不能仅凭一个有害例证明通用风险门控。',
              '所有标签均来自此前结果选择的配对预算干预，本轮只是新测该特征。没有新增 rollout、SR、阈值拟合或独立验证。若反向关系不延续，应如实记录假设未获支持，不能再次翻向或选择 first2 宣布成功。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    states=[analyze_state(label,args.root/'features'/label['state_id'])
            for label in read(args.root/'LABELS.json')['rows']]
    slices=sliced_summary(states)
    verification=dict(states=len(states),low_exact=len(states),high_exact=len(states),
        feature_formula_exact=len(states),unchanged_inputs=len(states),
        measured_counts_per_state=COUNTS,full_suffix_artifact_consumed=False)
    result=dict(states=states,slices=slices,verification_summary=verification,
        primary_signal='Unchanged first8 RMS of clean_refreshed minus clean_cached at identical step6 input',
        prespecified_direction='Rescue lower than harm; rescue lower than tie reported separately',
        secondary_scope='first2 descriptive only, never selected instead of primary',
        dataset_scope='Remaining 30 outcome-selected development states with newly measured late61 features; original12 excluded from all metrics',
        threshold_policy='No threshold fit; fixed-direction pair ordering and complete state table only',
        world_scope='Current-world total block refresh, not isolated world contribution',
        continuation_policy='Scalar exact-gate receipts only; DIAGNOSTICS.npz never consumed',
        deployment_cost=dict(decision_fresh=61,low_total=97,upgrade_total=193,average_formula='97+96q',fixed165_break_even_q=68/96),
        caveat='Development reserve expansion, not independent unselected SR validation; no new rollout, success rate or measured speedup.')
    output=args.root/'results';output.mkdir(parents=True,exist_ok=True)
    (output/'LATE61_HOLDOUT_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows=[r for s in states for r in s['rows']]
    with (output/'late61_scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'REPORT_ZH.md').write_text(report(result))
    (output/'COMPLETE.json').write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
