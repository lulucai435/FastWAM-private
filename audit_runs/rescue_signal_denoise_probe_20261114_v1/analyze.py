"""CPU readout of fixed common-noise action denoising consistency.

Intended noise-clean is the primary training-form target. The target adjusted
for BF16 input casting is only a numerical-sensitivity diagnostic. All MSEs
and paired differences are accumulated in float64 from saved native values.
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
BUDGETS = (97, 165)
WORLDS = ('current', 'previous_image_current_context')
NOISES = ('positive', 'negative')
SCOPES = (('first8', 8), ('first2', 2))


def read(path):
    return json.loads(Path(path).read_text())


def array(features, key, shape):
    value = np.asarray(features[key], dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError((key, value.shape, shape, 'shape or nonfinite'))
    return value


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def signs(a, b):
    if a == 0 or b == 0:
        return 'contains_exact_zero'
    return 'same_sign' if a * b > 0 else 'opposite_sign'


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(count=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()),
                positive=int((a > 0).sum()), negative=int((a < 0).sum()),
                exact_zero=int((a == 0).sum()), values=a.tolist())


def loss_readout(predictions, target, length):
    # e has axes noise, budget, world, token, coordinate. Pair before averaging
    # to avoid subtracting nearly equal large aggregate losses unnecessarily.
    e = predictions[..., :length, :] - target[:, :, None, :length, :]
    losses = np.mean(e * e, axis=(-2, -1))
    pair = (e[:, 0] - e[:, 1]) * (e[:, 0] + e[:, 1])
    gain = np.mean(pair, axis=(-2, -1))
    score = np.mean(pair[:, 0] - pair[:, 1], axis=(-2, -1))
    simple_gain = losses[:, 0] - losses[:, 1]
    simple_score = simple_gain[:, 0] - simple_gain[:, 1]
    if not np.allclose(gain, simple_gain, atol=1e-12, rtol=1e-10):
        raise ValueError('Paired and direct gain disagree beyond float64 rounding')
    if not np.allclose(score, simple_score, atol=1e-12, rtol=1e-10):
        raise ValueError('Paired and direct world contrast disagree')
    return dict(losses=losses, gain=gain, score=score,
                max_double_aggregation_error=float(max(np.max(np.abs(gain-simple_gain)),
                                                        np.max(np.abs(score-simple_score)))))


def analyze_state(label, folder):
    metadata = read(folder / 'METADATA.json')
    for key, expected in [('budget_order', BUDGETS), ('world_order', WORLDS),
                          ('noise_order', NOISES), ('scopes', tuple(s[0] for s in SCOPES))]:
        if tuple(metadata[key]) != expected:
            raise ValueError((key, metadata[key], expected))
    if metadata['sigma'] != .5 or metadata['actual_extra_postblock_calls'] != 242:
        raise ValueError('Frozen sigma or diagnostic cost changed')
    with np.load(folder / 'FEATURES.npz', allow_pickle=False) as archive:
        f = {k: archive[k] for k in archive.files}
    clean = array(f, 'candidates', (2, 32, 14))
    noise = array(f, 'noise', (2, 32, 14))
    x = array(f, 'actual_noised', (2, 2, 32, 14))
    uncast = array(f, 'noised_before_cast', (2, 2, 32, 14))
    pred = array(f, 'predictions', (2, 2, 2, 32, 14))
    intended = array(f, 'intended_target', (2, 2, 32, 14))
    effective = array(f, 'effective_target', (2, 2, 32, 14))
    sigma = float(metadata['sigma'])
    if not np.array_equal(noise[0], -noise[1]):
        raise ValueError('Noise pair is not exactly antithetic')
    clean32, noise32, x32 = clean.astype('float32'), noise.astype('float32'), x.astype('float32')
    expected_intended = noise32[:, None] - clean32[None]
    expected_effective = (x32 - clean32[None]) / np.float32(sigma)
    expected_uncast = np.float32(1-sigma)*clean32[None] + np.float32(sigma)*noise32[:, None]
    for name, actual, expected in [('intended target', intended, expected_intended),
                                    ('effective target', effective, expected_effective),
                                    ('uncast noisy input', uncast, expected_uncast)]:
        if not np.array_equal(actual, expected.astype('float64')):
            raise ValueError((name, float(np.abs(actual-expected).max())))
    for bi, b in enumerate(BUDGETS):
        baseline = array(f, f'baseline_clean{b}_tokens', (1, 8, 14))
        if not np.array_equal(baseline[0], clean[bi, :8]):
            raise ValueError(('baseline/candidate mismatch', b))
    stored_ratio = array(f, 'budget_input_retained_ratio', (2,))
    stored_fraction = array(f, 'budget_input_difference_fraction', (2,))
    stored_quantization = array(f, 'quantization_rms', (2, 2))
    quantization = np.sqrt(np.mean((x-uncast)**2, axis=(-2, -1)))
    native_pair = x[:, 1] - x[:, 0]
    uncast_pair = uncast[:, 1] - uncast[:, 0]
    native_rms = np.sqrt(np.mean(native_pair**2, axis=(-2, -1)))
    uncast_rms = np.sqrt(np.mean(uncast_pair**2, axis=(-2, -1)))
    retained = native_rms / np.maximum(uncast_rms, 1e-12)
    fraction = np.mean(x[:, 1] != x[:, 0], axis=(-2, -1))
    for actual, expected, name in [(stored_ratio, retained, 'retained ratio'),
                                   (stored_fraction, fraction, 'difference fraction'),
                                   (stored_quantization, quantization, 'quantization RMS')]:
        if not np.allclose(actual, expected, atol=1e-8, rtol=1e-5):
            raise ValueError((name, actual.tolist(), expected.tolist()))
    basic = {k: label[k] for k in ('state_id', 'task', 'scene', 'group', 'index', 'delta_sr')}
    rows, controls = [], []
    for scope, n in SCOPES:
        main = loss_readout(pred, intended, n)
        diagnostic = loss_readout(pred, effective, n)
        identical_pred = pred.copy()
        identical_pred[:, :, 1] = identical_pred[:, :, 0]
        identity = loss_readout(identical_pred, intended, n)['score']
        swapped = loss_readout(pred[:, :, ::-1], intended, n)['score']
        if not np.array_equal(identity, np.zeros(2)) or not np.array_equal(swapped, -main['score']):
            raise ValueError('Algebraic identity/swap controls failed')
        controls.append(dict(scope=scope, identity_exact=True, swap_exact=True,
                             max_double_aggregation_error=max(main['max_double_aggregation_error'],
                                                              diagnostic['max_double_aggregation_error'])))
        for ni, name in enumerate((*NOISES, 'antithetic_mean')):
            choose = lambda values: float(values[ni]) if ni < 2 else float(np.mean(values))
            row = dict(**basic, scope=scope, noise=name,
                       world_contrast=choose(main['score']),
                       current_gain=choose(main['gain'][:, 0]),
                       previous_gain=choose(main['gain'][:, 1]),
                       effective_target_world_contrast_diagnostic=choose(diagnostic['score']),
                       effective_target_current_gain_diagnostic=choose(diagnostic['gain'][:, 0]),
                       effective_target_previous_gain_diagnostic=choose(diagnostic['gain'][:, 1]))
            row['target_variant_contrast_sign_relation'] = signs(row['world_contrast'], row['effective_target_world_contrast_diagnostic'])
            row['target_variant_gain_sign_relation'] = signs(row['current_gain'], row['effective_target_current_gain_diagnostic'])
            for bi, budget in enumerate(BUDGETS):
                for wi, world in enumerate(('current', 'previous')):
                    row[f'loss_{budget}_{world}'] = choose(main['losses'][:, bi, wi])
                    row[f'effective_target_loss_{budget}_{world}_diagnostic'] = choose(diagnostic['losses'][:, bi, wi])
            rows.append(row)
    diagnostics = dict(
        candidate_delta_rms=rms(clean[1]-clean[0]),
        candidate_first8_delta_rms=rms(clean[1, :8]-clean[0, :8]),
        native_noisy_pair_rms=native_rms.tolist(), uncast_noisy_pair_rms=uncast_rms.tolist(),
        noisy_pair_retained_ratio=retained.tolist(), noisy_pair_difference_fraction=fraction.tolist(),
        noisy_pair_identical_fraction=(1-fraction).tolist(),
        quantization_rms=quantization.tolist(),
        effective_minus_intended_target_rms=np.sqrt(np.mean((effective-intended)**2,axis=(-2,-1))).tolist(),
        exact_antithetic_noise=True, exact_intended_target=True, exact_effective_target=True,
        exact_uncast_noisy_input=True, controls=controls,
        prediction_world_delta_rms_by_noise_budget=np.sqrt(np.mean((pred[:,:,0]-pred[:,:,1])**2,axis=(-2,-1))).tolist())
    antithetic = {}
    for scope, _ in SCOPES:
        parts = [row for row in rows if row['scope']==scope and row['noise']!='antithetic_mean']
        antithetic[scope] = dict(world_contrast_sign_relation=signs(parts[0]['world_contrast'],parts[1]['world_contrast']),
                                current_gain_sign_relation=signs(parts[0]['current_gain'],parts[1]['current_gain']))
    return dict(**basic, short_name=f"{label['task']}/{label['scene']}/p{label['index']}",
                metadata=metadata, diagnostics=diagnostics, antithetic=antithetic, rows=rows)


def outcome_summary(states):
    out=[]
    for scope,_ in SCOPES:
        for metric in ('world_contrast','current_gain'):
            for label in (1,0,-1):
                selected=[r for s in states for r in s['rows'] if r['scope']==scope and
                          r['noise']=='antithetic_mean' and r['delta_sr']==label]
                if selected:
                    out.append(dict(scope=scope,metric=metric,delta_sr=label,
                                    state_ids=[r['state_id'] for r in selected],
                                    **describe([r[metric] for r in selected])))
    return out


def report(result):
    fmt=lambda v:f'{v:.6g}'
    lines=['# 第七轮：相同噪声下的世界条件动作去噪一致性','',
           f"完成 {len(result['states'])} 个已有结果选定的开发状态。主目标固定为训练形式 noise−candidate；BF16 输入舍入后修正的 target 只作数值敏感性诊断。",
           '在公共 33 个 fresh block 后，分别执行 97/165 的真实早期分叉，得到两条完整 32×14 的早期 clean 动作候选。固定 sigma=0.5，对两候选施加相同的正、负一对高斯噪声。每种候选与噪声都由完整 30 层 fresh 去噪器评估当前图像和上次图像；两种图像都固定当前 proprio、prompt 和 action context。',
           'L 为去噪速度预测与 noise−candidate 的 MSE。G_current=L97,current−L165,current；G_previous=L97,previous−L165,previous；主信号 S=G_current−G_previous。正 S 假设表示当前世界额外支持高预算候选。G_current 是直接当前条件对照。',
           '固定前 8 个执行动作作为主范围，前 2 个动作作为预先指定的次范围；使用全部 14 个动作坐标。正负噪声分别保留并取均值，它们不是两个环境样本。MSE 与配对差值从保存张量在 CPU float64 下计算，没有阈值、符号、层或视图搜索。','',
           '## 全部状态的固定读出','',
           '|状态|已有标签|范围|S 正噪声|S 负噪声|S 均值|当前 G 均值|噪声 S 方向|修正 target 的 S 均值（诊断）|',
           '|---|---:|---|---:|---:|---:|---:|---|---:|']
    for s in result['states']:
        for scope,_ in SCOPES:
            rows={r['noise']:r for r in s['rows'] if r['scope']==scope}; m=rows['antithetic_mean']
            lines.append(f"|{s['short_name']}|{s['delta_sr']:+d}|{scope}|{fmt(rows['positive']['world_contrast'])}|{fmt(rows['negative']['world_contrast'])}|{fmt(m['world_contrast'])}|{fmt(m['current_gain'])}|{s['antithetic'][scope]['world_contrast_sign_relation']}|{fmt(m['effective_target_world_contrast_diagnostic'])}|")
    lines += ['', '## 输入量化与数值诊断','',
              '|状态|候选前 8 差 RMS|正/负噪声后候选差 RMS|正/负候选差保留比例|正/负完全相同元素比例|',
              '|---|---:|---|---|---|']
    for s in result['states']:
        d=s['diagnostics']; pair=lambda k:'/'.join(fmt(v) for v in d[k])
        lines.append(f"|{s['short_name']}|{fmt(d['candidate_first8_delta_rms'])}|{pair('native_noisy_pair_rms')}|{pair('noisy_pair_retained_ratio')}|{pair('noisy_pair_identical_fraction')}|")
    n=result['numerical_summary']
    lines += ['', f"原训练 target、舍入修正 target、噪声反对称性、噪声混合公式均在 {n['states']} 个状态逐元素校验通过。配对公式与先分别求损失再相减的 float64 最大差为 {fmt(n['max_double_aggregation_error'])}。",
              f"两个固定范围的均值中，原训练/修正 target 的 S 严格反号 {n['target_variant_mean_contrast_opposite_signs']}/{2*n['states']}；正/负噪声的 S 严格反号 {n['antithetic_contrast_opposite_signs']}/{2*n['states']}。这些项反映读出稳定性，不能据标签选择较有利的 target 或噪声。",
              '同图 S=0、交换图像 S 反号的检查由已保存预测构造，属于公式代数检查，未额外调用模型，不能证明图像内容与任务收益有关。','',
              '## 标签分组描述','',
              '|范围|读出|已有标签|状态数|均值|中位|最小/最大|正/负/零|',
              '|---|---|---:|---:|---:|---:|---|---|']
    for s in result['outcome_summary']:
        lines.append(f"|{s['scope']}|{s['metric']}|{s['delta_sr']:+d}|{s['count']}|{fmt(s['mean'])}|{fmt(s['median'])}|{fmt(s['minimum'])}/{fmt(s['maximum'])}|{s['positive']}/{s['negative']}/{s['exact_zero']}|")
    lines += ['', '## 成本与解释边界','',
              '每状态公共 33 次后增加 2 次分叉 fresh，以及 2 候选×2 图像×2 噪声×30 层=240 次诊断 fresh，总计 275 次。它是为筛选机制而做的较贵诊断，成本已经超过低预算与高预算之间的节省空间，不能直接作为在线预算选择器，也不能据此声称加速。',
              '候选是模型自身生成的早期动作估计，未完整运行两个预算的后缀。训练形式去噪 MSE 可以衡量固定条件下的自一致性，但不是动作成功概率或校准的似然；模型生成并评价自己的候选可能偏好某类收缩或平滑动作。',
              '上一图像在当前 proprio/prompt 下重新编码，因此这里改变的是图像条件，不能把它解释为真实回到旧状态。固定一对噪声不等于对噪声期望的精确估计。12 个状态含 2 个救回、6 个有害、4 个无变化，来自已有干预结果选择；没有新增 rollout、SR 或独立验证。', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    states=[analyze_state(label,args.root/'features'/label['state_id'])
            for label in read(args.root/'LABELS.json')['rows']]
    means=[r for s in states for r in s['rows'] if r['noise']=='antithetic_mean']
    numerical=dict(states=len(states),readout_rows=sum(len(s['rows']) for s in states),
        exact_formula_states=len(states),
        max_double_aggregation_error=max(c['max_double_aggregation_error'] for s in states for c in s['diagnostics']['controls']),
        target_variant_mean_contrast_opposite_signs=sum(r['target_variant_contrast_sign_relation']=='opposite_sign' for r in means),
        target_variant_mean_gain_opposite_signs=sum(r['target_variant_gain_sign_relation']=='opposite_sign' for r in means),
        antithetic_contrast_opposite_signs=sum(a['world_contrast_sign_relation']=='opposite_sign' for s in states for a in s['antithetic'].values()),
        antithetic_gain_opposite_signs=sum(a['current_gain_sign_relation']=='opposite_sign' for s in states for a in s['antithetic'].values()),
        full_identical_noisy_candidate_pairs=sum(v==0 for s in states for v in s['diagnostics']['native_noisy_pair_rms']))
    result=dict(states=states,numerical_summary=numerical,outcome_summary=outcome_summary(states),
        primary_target='noise minus clean candidate, float32 subtraction as in training; float64 loss accumulation',
        numerical_diagnostic_target='(BF16 noisy input promoted to float32 minus clean)/sigma; never selected by labels',
        fixed_signal='S=(L97current-L165current)-(L97previous-L165previous); positive supports high budget',
        scopes=[s[0] for s in SCOPES],noise_policy='antithetic pair mean, components retained, not independent environment samples',
        cost=dict(common_fresh=33,branch_fresh=2,diagnostic_fresh=240,total_fresh=275,deployment_ready=False),
        caveat='Outcome-selected development data; no new rollout, SR, fitted threshold, completed budget suffix, calibrated success probability or speedup claim.')
    output=args.root/'results'; output.mkdir(parents=True,exist_ok=True)
    (output/'DENOISE_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    rows=[r for s in states for r in s['rows']]
    with (output/'denoise_scores.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'REPORT_ZH.md').write_text(report(result))
    (output/'COMPLETE.json').write_text(json.dumps(numerical,indent=2,allow_nan=False)+'\n')
    print(json.dumps(numerical,indent=2))


if __name__=='__main__':
    main()
