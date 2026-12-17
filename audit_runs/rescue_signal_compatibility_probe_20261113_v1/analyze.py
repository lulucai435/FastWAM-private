"""CPU analysis of fixed early-action/world compatibility readouts.

The sign, two readouts, one action layer and four world groups are fixed before
reading labels. No threshold, layer, head, query or view is selected by outcome.
Only early third-step branch latents and current/immediate-previous world keys
are consumed; this is not a learned success or retrieval probability.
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
READOUTS = ('raw_scaled_dot', 'cosine')
GROUPS = ('all', 'head', 'left', 'right')


def read(path):
    return json.loads(Path(path).read_text())


def finite_array(features, key, shape=None):
    value = np.asarray(features[key], dtype=np.float64)
    if shape is not None and value.shape != shape:
        raise ValueError((key, value.shape, shape))
    if not np.isfinite(value).all():
        raise ValueError((key, 'nonfinite'))
    return value


def signs(a, b):
    if a == 0 or b == 0:
        return 'contains_exact_zero'
    return 'same_sign' if a * b > 0 else 'opposite_sign'


def describe(values):
    a = np.asarray(values, dtype=float)
    return dict(count=int(a.size), median=float(np.median(a)),
                mean=float(a.mean()), minimum=float(a.min()), maximum=float(a.max()),
                positive=int((a > 0).sum()), negative=int((a < 0).sum()),
                exact_zero=int((a == 0).sum()), values=a.tolist())


def analyze_state(label, folder):
    metadata = read(folder / 'METADATA.json')
    for key, expected in [('readout_names', READOUTS), ('budget_order', BUDGETS),
                          ('world_order', ('current', 'previous')), ('scope_names', GROUPS)]:
        if tuple(metadata[key]) != expected:
            raise ValueError((key, metadata[key], expected))
    with np.load(folder / 'FEATURES.npz', allow_pickle=False) as archive:
        features = {key: archive[key] for key in archive.files}
    heads, dim = int(metadata['num_heads']), int(metadata['head_dim'])
    lme = finite_array(features, 'compatibility_logmeanexp', (2, 2, 2, 4))
    margin = finite_array(features, 'compatibility_margin', (2, 2, 4))
    delta = finite_array(features, 'compatibility_delta', (2, 4))
    margin64 = finite_array(features, 'compatibility_margin_float64', (2, 2, 4))
    delta64 = finite_array(features, 'compatibility_delta_float64', (2, 4))
    precision_difference = finite_array(features, 'delta_fp32_minus_fp64', (2, 4))
    precision_relative = finite_array(features, 'delta_precision_relative_error', (2, 4))
    qnorm = finite_array(features, 'q_norm_by_budget_head_query', (2, heads, 8))
    knorm = finite_array(features, 'k_norm_by_world_head_token', (2, heads, 120))
    qcos = finite_array(features, 'q_pair_cosine_by_head_query', (heads, 8))
    kcos = finite_array(features, 'k_pair_cosine_by_head_token', (heads, 120))
    scalar = lambda key: float(finite_array(features, key).reshape(()))
    q_rms97 = float(np.sqrt(np.mean(qnorm[0] ** 2) / dim))
    q_rms165 = float(np.sqrt(np.mean(qnorm[1] ** 2) / dim))
    k_rms_previous = float(np.sqrt(np.mean(knorm[1] ** 2) / dim))
    diagnostics = dict(
        query_delta_rms=scalar('q_rms_difference'),
        query_delta_relative_rms=scalar('q_rms_difference') / q_rms97 if q_rms97 else None,
        query_rms97=q_rms97, query_rms165=q_rms165,
        query_norm_mean97=float(qnorm[0].mean()), query_norm_mean165=float(qnorm[1].mean()),
        query_element_difference_fraction=scalar('q_element_difference_fraction'),
        query_pair_cosine_mean=float(qcos.mean()), query_pair_cosine_min=float(qcos.min()),
        world_delta_rms=scalar('k_rms_difference'),
        world_delta_relative_rms=scalar('k_rms_difference') / k_rms_previous if k_rms_previous else None,
        world_element_difference_fraction=scalar('k_element_difference_fraction'),
        identity_margin_max_abs=scalar('identity_margin_max_abs'),
        identity_delta_max_abs=scalar('identity_delta_max_abs'),
        swap_margin_error_max_abs=scalar('swap_margin_error_max_abs'),
        swap_delta_error_max_abs=scalar('swap_delta_error_max_abs'),
        same_image_max_abs=max(scalar('identity_margin_max_abs'), scalar('identity_delta_max_abs')),
        swap_max_abs_residual=max(scalar('swap_margin_error_max_abs'), scalar('swap_delta_error_max_abs')),
        identity_exact=bool(np.asarray(features['identity_exact']).reshape(())),
        swap_exact=bool(np.asarray(features['swap_exact']).reshape(())),
        max_abs_fp32_minus_fp64=float(np.abs(precision_difference).max()),
        max_delta_precision_relative_error=float(precision_relative.max()),
        q_norm_delta_by_head=finite_array(features, 'q_norm_delta_by_head', (heads,)).tolist(),
        k_norm_delta_by_head=finite_array(features, 'k_norm_delta_by_head', (heads,)).tolist())
    world_diagnostics = {}
    for group in GROUPS:
        indices = list(range(120)) if group == 'all' else metadata['view_token_indices'][group]
        cur = knorm[0][:, indices]
        prev = knorm[1][:, indices]
        world_diagnostics[group] = dict(
            token_count=len(indices), current_norm_mean=float(cur.mean()),
            previous_norm_mean=float(prev.mean()),
            current_previous_norm_ratio=float(cur.mean() / prev.mean()) if prev.mean() else None,
            paired_cosine_mean=float(kcos[:, indices].mean()))
    basic = {key: label[key] for key in ['state_id', 'task', 'scene', 'group', 'index', 'delta_sr']}
    rows = []
    for ri, method in enumerate(READOUTS):
        for si, group in enumerate(GROUPS):
            row = dict(**basic, readout=method, world_group=group,
                       margin97=float(margin[ri, 0, si]), margin165=float(margin[ri, 1, si]),
                       margin165_minus97=float(delta[ri, si]),
                       margin97_float64_diagnostic=float(margin64[ri, 0, si]),
                       margin165_float64_diagnostic=float(margin64[ri, 1, si]),
                       delta_float64_diagnostic=float(delta64[ri, si]),
                       delta_fp32_minus_fp64=float(precision_difference[ri, si]),
                       delta_precision_relative_error=float(precision_relative[ri, si]),
                       fp32_float64_sign_relation=signs(delta[ri, si], delta64[ri, si]),
                       raw_cosine_sign_relation=signs(delta[0, si], delta[1, si]))
            for bi, budget in enumerate(BUDGETS):
                for wi, world in enumerate(('current', 'previous')):
                    row[f'logmeanexp_{budget}_{world}'] = float(lme[ri, bi, wi, si])
            rows.append(row)
    return dict(**basic, short_name=f"{label['task']}/{label['scene']}/p{label['index']}",
                metadata=metadata, diagnostics=diagnostics,
                world_diagnostics=world_diagnostics, margins=rows)


def outcome_summary(states, groups):
    rows = [row for state in states for row in state['margins']]
    out = []
    for method in READOUTS:
        for group in groups:
            for label in (1, 0, -1):
                selected = [r for r in rows if r['readout'] == method and
                            r['world_group'] == group and r['delta_sr'] == label]
                if selected:
                    out.append(dict(readout=method, world_group=group, delta_sr=label,
                                    state_ids=[r['state_id'] for r in selected],
                                    **describe([r['margin165_minus97'] for r in selected])))
    return out


def report(result):
    fmt = lambda value: 'NA' if value is None else f'{value:.6g}'
    lines = ['# 第六轮：早期动作与当前/前一帧世界的固定 compatibility margin', '',
             f"固定 {len(result['states'])} 个已有历史的开发状态；两种读出、all-world 与三个视图均预先指定。没有新增 SR、完整后缀、proprio 差、方向翻转或阈值搜索。",
             '97/165 各自在第三步之后的 latent，进入相同下一去噪步的 action layer 0 产生 Q；每个预算的同一 Q 分别与当前及紧邻前一观测的 video K0 比较。',
             '对每个 head 和 8 个动作 query，先在指定 world key 集合上取 logmeanexp，再取 current−previous，最后平均全部 head/query 得到 M_b。固定主方向为 M165−M97。',
             'raw 使用模型的 attention dot-product 缩放；cosine 使用单位范数 Q/K 的预先固定读出。两者量纲不同，仅并列解释方向与范数敏感性。这个分数没有经过成功或检索训练，不是成功概率或检索概率。', '',
             '## 数值检查与输入变化', '',
             f"same-image exact {result['numerical_summary']['identity_exact_states']}/{len(result['states'])}；swap exact {result['numerical_summary']['swap_exact_states']}/{len(result['states'])}。same-image 最大绝对值 {fmt(result['numerical_summary']['same_image_max_abs'])}；swap 最大残差 {fmt(result['numerical_summary']['swap_max_abs_residual'])}。",
             'float64 仅对同一 native Q/K 评估舍入影响，保留为数值诊断，不是另选候选。', '',
             '|状态|Q 差 RMS|Q 差/97 RMS|Q 配对 cosine|K 差/前帧 RMS|K 配对 cosine|K 当前/前帧范数比|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for state in result['states']:
        d = state['diagnostics']
        w = state['world_diagnostics']['all']
        lines.append(f"|{state['short_name']}|{fmt(d['query_delta_rms'])}|{fmt(d['query_delta_relative_rms'])}|{fmt(d['query_pair_cosine_mean'])}|{fmt(d['world_delta_relative_rms'])}|{fmt(w['paired_cosine_mean'])}|{fmt(w['current_previous_norm_ratio'])}|")
    lines += ['', 'same-image/swap 是代数与数值检查，不证明任务有效性。Q 的非零差与其尺度同时保留，避免把近乎相同候选的 margin 差过度解释。', '',
              '## 全 world 的固定方向逐状态比较', '',
              '|状态|原标签|raw M97|raw M165|raw 差|cos M97|cos M165|cos 差|raw/cos 符号|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for state in result['states']:
        rr = {r['readout']: r for r in state['margins'] if r['world_group'] == result['world_groups'][0]}
        raw, cos = rr['raw_scaled_dot'], rr['cosine']
        values = [raw['margin97'], raw['margin165'], raw['margin165_minus97'],
                  cos['margin97'], cos['margin165'], cos['margin165_minus97']]
        lines.append(f"|{state['short_name']}|{state['delta_sr']:+d}|" + '|'.join(fmt(x) for x in values) + f"|{signs(values[2], values[5])}|")
    lines += ['', '## 固定视图分解', '',
              'head/left/right 对应 80/20/20 个 world tokens；logmeanexp 已除以各集合 token 数。三个视图均保留，不按标签择优。每格为 raw 差 / cosine 差。', '',
              '|状态|head|left|right|全 world raw 数值误差|全 world cos 数值误差|',
              '|---|---|---|---|---:|---:|']
    for state in result['states']:
        lookup = {(r['readout'], r['world_group']): r for r in state['margins']}
        cells = [f"{fmt(lookup['raw_scaled_dot', g]['margin165_minus97'])} / {fmt(lookup['cosine', g]['margin165_minus97'])}" for g in GROUPS[1:]]
        errors = [fmt(lookup[m, 'all']['delta_fp32_minus_fp64']) for m in READOUTS]
        lines.append(f"|{state['short_name']}|" + '|'.join(cells + errors) + '|')
    lines += ['', f"数值误差列为 fp32−float64；全 8 固定读出中，严格反号 {result['numerical_summary']['fp32_float64_opposite_sign_rows']} / {result['numerical_summary']['margin_rows']} 行，最大绝对误差 {fmt(result['numerical_summary']['max_abs_fp32_minus_fp64'])}。逐行 float64 margin、相对误差和符号关系均保留在 JSON/CSV。"]
    lines += ['', '## 原标签分组，仅作开发集描述', '',
              '|读出|世界集合|原标签|状态数|差值中位|最小/最大|正/负/零|',
              '|---|---|---:|---:|---:|---|---|']
    for row in result['outcome_summary']:
        if row['world_group'] != 'all':
            continue
        lines.append(f"|{row['readout']}|{row['world_group']}|{row['delta_sr']:+d}|{row['count']}|{fmt(row['median'])}|{fmt(row['minimum'])}/{fmt(row['maximum'])}|{row['positive']}/{row['negative']}/{row['exact_zero']}|")
    lines += ['', '固定方向下必须同时检查 mug8p6 救回、mug9p6 不变、mug3p32 有害、handover3p1 救回和其余有害状态；不选择某个最有利的视图、head 或 query。',
              'raw 与 cosine 的变化可以暴露范数敏感性，但不能把两者差异定量归因为单一范数因素：归一化也改变了 logmeanexp 的尺度。当前与前帧 world 的内容、范数和位置均可能变化。',
              '12 个状态来自既有结果选定的开发集，标签分组不构成独立验证；三个视图、head 和动作 query 都不是新增环境样本。较大的 margin 只表示在这个固定读出下更偏向当前 world，早期 compatibility 不等于最终动作收益。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    labels = read(args.root / 'LABELS.json')['rows']
    states = [analyze_state(label, args.root / 'features' / label['state_id']) for label in labels]
    rows = [row for state in states for row in state['margins']]
    summary = dict(
        states=len(states), margin_rows=len(rows),
        identity_exact_states=sum(s['diagnostics']['identity_exact'] for s in states),
        swap_exact_states=sum(s['diagnostics']['swap_exact'] for s in states),
        same_image_max_abs=max(s['diagnostics']['same_image_max_abs'] for s in states),
        swap_max_abs_residual=max(s['diagnostics']['swap_max_abs_residual'] for s in states),
        exact_identical_query_states=sum(s['diagnostics']['query_element_difference_fraction'] == 0 for s in states),
        max_abs_fp32_minus_fp64=max(abs(r['delta_fp32_minus_fp64']) for r in rows),
        fp32_float64_opposite_sign_rows=sum(r['fp32_float64_sign_relation'] == 'opposite_sign' for r in rows),
        fp32_float64_exact_zero_rows=sum(r['fp32_float64_sign_relation'] == 'contains_exact_zero' for r in rows))
    result = dict(states=states, readouts=list(READOUTS), world_groups=list(GROUPS),
                  numerical_summary=summary, outcome_summary=outcome_summary(states, GROUPS),
                  fixed_direction='M165 - M97; M_b = mean_head_query(logmeanexp(current K) - logmeanexp(previous K))',
                  precision_policy='Float64 on the same native Q/K is a numerical diagnostic, not an additional candidate.',
                  caveat='Outcome-selected development states only; no fitted threshold, selected view/head/query, full suffix, new SR, success/retrieval probability or deployment claim.')
    output = args.root / 'results'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'COMPATIBILITY_RESULTS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    flat = []
    for state in states:
        for row in state['margins']:
            cell = dict(row)
            cell.update({'world_' + k: v for k, v in state['world_diagnostics'][row['world_group']].items()})
            cell.update({k: v for k, v in state['diagnostics'].items() if not isinstance(v, list)})
            flat.append(cell)
    with (output / 'compatibility_margins.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    (output / 'REPORT_ZH.md').write_text(report(result))
    (output / 'COMPLETE.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
