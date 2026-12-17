"""Fixed late61 refresh-magnitude readout, without full-suffix feature access.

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


def add_descriptive_ranks(states):
    rankings = []
    comparisons = []
    for scope, _ in SCOPES:
        rows = [r for s in states for r in s['rows'] if r['scope'] == scope]
        for row in rows:
            larger = sum(r['refresh_rms'] > row['refresh_rms'] for r in rows)
            equal = sum(r['refresh_rms'] == row['refresh_rms'] for r in rows)
            row['descending_rank'] = 1 + larger + (equal-1)/2
        ordered = sorted(rows, key=lambda r: (-r['refresh_rms'],r['state_id']))
        rankings.append(dict(scope=scope, rows=ordered))
        positive = [r for r in rows if r['delta_sr'] == 1]
        harmful = [r for r in rows if r['delta_sr'] == -1]
        pairs = [dict(rescue_state=p['state_id'], harmful_state=h['state_id'],
                      rescue_rms=p['refresh_rms'], harmful_rms=h['refresh_rms'],
                      relation='rescue_higher' if p['refresh_rms']>h['refresh_rms'] else
                               'harm_higher' if p['refresh_rms']<h['refresh_rms'] else 'equal')
                 for p in positive for h in harmful]
        comparisons.append(dict(scope=scope, pair_count=len(pairs),
            rescue_higher=sum(p['relation']=='rescue_higher' for p in pairs),
            harm_higher=sum(p['relation']=='harm_higher' for p in pairs),
            equal=sum(p['relation']=='equal' for p in pairs),pairs=pairs,
            interpretation='Descriptive ordering on selected states; pairs share states and are not independent samples'))
    return rankings, comparisons


def outcome_summary(states):
    out = []
    for scope,_ in SCOPES:
        for label in (1,0,-1):
            selected = [r for s in states for r in s['rows'] if r['scope']==scope and r['delta_sr']==label]
            if selected:
                out.append(dict(scope=scope,delta_sr=label,state_ids=[r['state_id'] for r in selected],
                                **describe([r['refresh_rms'] for r in selected])))
    return out


def report(result):
    fmt=lambda v:f'{v:.6g}'
    lines=['# 第八轮：低预算累计 61 次后的真实刷新修正量','',
           f"完成 {len(result['states'])} 个已有配对开发状态。主信号固定为第 7 次去噪（step 6）真实 22 层刷新相对全缓存复用的前 8 个动作 clean-estimate 差值 RMS；前 2 个动作是固定辅助范围。",
           '两种读出使用完全相同的 step 6 输入、sigma 和刷新前缓存。全缓存反事实只有缓存相加与 action head，不增加 fresh block。主假设为：修正越大，后续更值得升级；此假设需要同时面对救回、有害和不变状态，RMS 本身没有收益正负号。',
           '这是当前世界条件下的总刷新效果，包含动作自注意力、视觉读取与其余 block 计算；没有隔离世界信息贡献，不能称作纯世界价值。全部读出只来自继续完整后缀前保存的 FEATURES.npz。完整输出单独放在 DIAGNOSTICS.npz，本分析不读取该文件。','',
           '## 全部状态与固定范围','',
           '|状态|已有干预标签|前 8 RMS（主）|主读出降序名次|前 2 RMS（辅助）|真实 scheduler 更新差 RMS（前 8，仅诊断）|',
           '|---|---:|---:|---:|---:|---:|']
    for s in result['states']:
        rows={r['scope']:r for r in s['rows']};a,b=rows['first8'],rows['first2']
        lines.append(f"|{s['short_name']}|{s['delta_sr']:+d}|{fmt(a['refresh_rms'])}|{fmt(a['descending_rank'])}|{fmt(b['refresh_rms'])}|{fmt(a['native_scheduler_delta_rms_diagnostic'])}|")
    lines += ['', '## 已有标签分组描述','',
              '|范围|已有标签|状态数|均值|中位数|最小/最大|','|---|---:|---:|---:|---:|---|']
    for s in result['outcome_summary']:
        lines.append(f"|{s['scope']}|{s['delta_sr']:+d}|{s['count']}|{fmt(s['mean'])}|{fmt(s['median'])}|{fmt(s['minimum'])}/{fmt(s['maximum'])}|")
    lines += ['', '## 救回与有害状态的描述性排序','',
              '|范围|救回分数更高|有害分数更高|相同|共享状态的比较总数|','|---|---:|---:|---:|---:|']
    for c in result['rescue_harm_comparisons']:
        lines.append(f"|{c['scope']}|{c['rescue_higher']}|{c['harm_higher']}|{c['equal']}|{c['pair_count']}|")
    lines += ['', '这些比较重复使用同一批状态，只描述排序，不能作为新增样本数或独立验证。所有状态、两个固定范围均呈现，没有选择最有利范围或拟合阈值。前 8 个 token 的能量分布保存在 JSON 中，只作描述，未派生新选择器。','',
              '## 续跑、恢复与真实计算量','',
              f"低路径继续与原低 97 后缀逐元素一致 {result['verification_summary']['low_exact']}/{len(result['states'])}；恢复 common33 后的高路径与原高 165 后缀逐元素一致 {result['verification_summary']['high_exact']}/{len(result['states'])}。输入与缓存均未改变，signal 公式校验通过。",
              '每状态的离线核对实际 fresh：公共前缀 33 + 到决策点 28 + 低路径续跑 36 + 高路径恢复 132 + 独立低参考 64 + 独立高参考 132 = 425。这些独立参考与双路径核对只用于确认实现，不能混入上线预算口径。',
              '若部署该决策结构，不升级为 61+36=97；升级需恢复 common33 再执行高路径余下 132 次，总计 61+132=193。升级率 q 下平均 fresh 为 97+96q；q<70.83% 才少于固定 165。全缓存反事实无新增 fresh，但缓存相加、action head 和状态保存仍有开销，以上计数不是端到端加速比。','',
              '## 解释边界','',
              '本轮读取时刻比前几轮的累计 34 次更晚，测量的是实际 22 层集中刷新相对全缓存的改动。标签仍是已有单次 plan 预算干预所产生的最终 rollout 结果，而非“此刻修正幅度”的直接监督。修正很大可能有益，也可能有害；没有符号的幅度不足以自动代表计算价值。',
              '12 个状态包含 2 个救回、6 个有害、4 个不变，来自结果选定的开发状态；任务和阶段分布有限，handover 救回还包含上一个 plan 已升级的配对条件。没有新增 rollout、独立验证、SR 或实测部署速度。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    states=[analyze_state(label,args.root/'features'/label['state_id'])
            for label in read(args.root/'LABELS.json')['rows']]
    rankings,comparisons=add_descriptive_ranks(states)
    verification=dict(states=len(states),low_exact=len(states),high_exact=len(states),
                      feature_formula_exact=len(states),unchanged_inputs=len(states),
                      measured_counts_per_state=COUNTS,full_suffix_artifact_consumed=False)
    result=dict(states=states,rankings=rankings,rescue_harm_comparisons=comparisons,
        outcome_summary=outcome_summary(states),verification_summary=verification,
        primary_signal='RMS over first8 actions and all14 coordinates of clean_refreshed minus clean_cached at the identical step6 input',
        secondary_scope='first2, fixed before results',
        direction='Larger magnitude hypothesized to need more compute; not a signed value or success probability',
        world_scope='Current-world total block refresh; no isolation of world contribution',
        scheduler_delta_policy='Native scheduler action-state update difference is diagnostic only, never the primary ranking',
        continuation_policy='Read scalar exact-gate receipts only; never open DIAGNOSTICS.npz or use completed suffix actions as features',
        deployment_cost=dict(decision_fresh=61,low_total=97,upgrade_total=193,average_formula='97+96q',fixed165_break_even_q=68/96,
                             full_cached_counterfactual_fresh=0,zero_wallclock_overhead_claim=False),
        caveat='Outcome-selected development states only; no fit, threshold, independent validation, new rollout, SR or deployment speedup.')
    output=args.root/'results';output.mkdir(parents=True,exist_ok=True)
    (output/'LATE61_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows=[r for s in states for r in s['rows']]
    with (output/'late61_scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'REPORT_ZH.md').write_text(report(result))
    (output/'COMPLETE.json').write_text(json.dumps(verification,indent=2,allow_nan=False)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
