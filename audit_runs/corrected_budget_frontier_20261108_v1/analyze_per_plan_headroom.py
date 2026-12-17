"""Post-hoc budget-only analysis of the completed 24-state frontier.

Each budget has one fixed mask. Labels are known to the oracle; these frozen
trajectory observations are not newly executed adaptive rollouts.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from analyze_headroom import exact_oracle

ROOT = Path(__file__).resolve().parent
ATTEMPT = ROOT / 'attempts/local_20261108_01'
NAMES = ('terminal_plain_b97', 'qfixed_weighted_b124', 'exchange1', 'global50')
CAPS = (97, 111, 124, 138, 150, 165)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    receipt = read(ATTEMPT / 'COMPLETE.json')
    assert sha(ATTEMPT / 'SUMMARY.json') == receipt['files']['SUMMARY.json']
    summary = read(ATTEMPT / 'SUMMARY.json')
    states = read(ROOT / 'COHORT.json')['states']
    arms = {a['name']: a for a in summary['arms']}
    assert summary['cross_batch_anchor_actions_exact']
    errors = np.array([arms[name]['batches'][0]['quality']['rmse8']['samples'] for name in NAMES]).T
    calls = np.array([arms[name]['calls'] for name in NAMES])
    groups = {}
    for i, state in enumerate(states):
        groups.setdefault((state['task_name'], state['episode_index']), []).append(i)
    assert errors.shape == (24, 4) and len(groups) == 8
    assert all(len(indices) == 3 for indices in groups.values())
    grouped_errors = np.array([errors[indices].sum(0) for indices in groups.values()])
    fixed_episode = exact_oracle(grouped_errors, calls * 3, [cap * 3 for cap in CAPS])
    rows = exact_oracle(errors, calls, CAPS)
    for result, episode in zip(rows, fixed_episode):
        selected = np.array(result.pop('selected_indices'))
        histogram = np.bincount(selected, minlength=len(NAMES))
        expected, varying, plans = 0., 0, []
        for key, indices in groups.items():
            counts = np.bincount(selected[indices], minlength=len(NAMES))
            expected += float(counts @ errors[indices].mean(0))
            varying += len(set(selected[indices])) > 1
            plans.append(dict(task=key[0], episode=key[1], states=[states[i]['state_id'] for i in indices],
                              calls=calls[selected[indices]].tolist(), masks=[NAMES[selected[i]] for i in indices]))
        result.update(mask_histogram=dict(zip(NAMES, histogram.tolist())),
                      within_episode_random_expected_rmse8=expected / len(states),
                      global_random_expected_rmse8=float(histogram @ errors.mean(0) / len(states)),
                      episodes_with_different_plan_budgets=varying, selected_plans=plans,
                      episode_fixed_oracle=dict(mean_rmse8=episode['mean_rmse8'] / 3,
                          actual_mean_calls=episode['actual_mean_calls'] / 3,
                          scope='One fixed mask per episode; same cap, possibly different actual cost'),
                      fixed_global50_rmse8=float(errors[:, 3].mean()),
                      calls_reduction_vs_global50=1-result['actual_mean_calls']/165)
    leave_out = []
    for key, indices in groups.items():
        keep = np.ones(len(states), dtype=bool)
        keep[indices] = False
        result = exact_oracle(errors[keep], calls, [124])[0]
        reference = float(errors[keep, 3].mean())
        leave_out.append(dict(omitted_episode=list(key), actual_mean_calls=result['actual_mean_calls'],
                              oracle_rmse8=result['mean_rmse8'], global50_rmse8=reference,
                              oracle_over_global50=result['mean_rmse8']/reference))
    anchors = []
    for entry in arms['global50']['batches']:
        anchors.append(dict(batch=entry['batch'], **{key: val['mean'] for key, val in entry['latency_state_medians_ms'].items()}))
    tails = {}
    for name in ('terminal_plain_b97', 'terminal_plain_b111', 'qfixed_weighted_b124'):
        values = np.array(arms[name]['batches'][0]['quality']['rmse8']['samples'])
        indices = np.argsort(values-errors[:, 3])[-3:][::-1]
        tails[name] = [dict(state_id=states[i]['state_id'], task=states[i]['task_name'],
                           phase=states[i]['phase_fraction'], rmse8=float(values[i]),
                           global50_rmse8=float(errors[i, 3])) for i in indices]
    out = ATTEMPT / 'analysis/per_plan'
    out.mkdir(exist_ok=False)
    document = dict(posthoc=True, sr_measured=False, online_controller_fitted=False,
        scope='Four masks selected after inspecting this exploration. Exactly one mask per budget, no Full300 fallback. Oracle sees all errors. Same frozen trajectories, no closed-loop state changes simulated.',
        states=24, episodes=8, masks=list(NAMES), budgets=calls.tolist(), caps=rows,
        leave_one_episode_out_cap124=leave_out,
        leave_out_scope='Sensitivity check recomputing hindsight optima, not cross-validated prediction',
        global50_timing_anchors=anchors, tail_states=tails,
        sources={str(path):sha(path) for path in [ATTEMPT/'SUMMARY.json',ROOT/'COHORT.json',Path(__file__)]})
    (out / 'SUMMARY.json').write_text(json.dumps(document, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 每次plan选择预算的离线空间', '',
        '事后探索：四档每档固定一个mask，97=terminal、124=weighted fixed、138=exchange1、165=原G50；不允许同预算切换mask，也不使用Full300回退。24状态来自8条既有episode的三个阶段。知道所有误差后求最优选择，不是已训练控制器或闭环SR。', '',
        '| 平均调用cap | 实际平均调用 | plan级oracle RMSE8 | 同episode内匹配随机期望 | 每episode固定oracle RMSE8 | 改变预算的episode |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['mean_call_cap']} | {row['actual_mean_calls']:.3f} | {row['mean_rmse8']:.7f} | {row['within_episode_random_expected_rmse8']:.7f} | {row['episode_fixed_oracle']['mean_rmse8']:.7f} | {row['episodes_with_different_plan_budgets']}/8 |")
    target = next(row for row in rows if row['mean_call_cap']==124)
    lines += ['', f"固定G50的RMSE8={errors[:,3].mean():.7f}，调用165。cap124下，plan级oracle平均调用{target['actual_mean_calls']:.3f}（减少{target['calls_reduction_vs_global50']*100:.2f}%），误差{target['mean_rmse8']:.7f}；7/8条episode在三个采样阶段使用不同预算。调用减少不等于完整plan加速。", '',
        '任务内随机期望保留每条episode中oracle选出的完整预算直方图，因此计算量完全相同；它能排除仅靠任务间分预算的解释。每episode固定oracle使用相同预算cap，但由于整数粒度，实际计算量不一定相等，不能把两者相减称为严格同成本收益。', '',
        f"依次删除一整条episode并重算cap124下的oracle后，oracle/G50误差比范围为{min(r['oracle_over_global50'] for r in leave_out):.4f}—{max(r['oracle_over_global50'] for r in leave_out):.4f}。这只检查结论是否完全由某一条episode决定，不是留任务泛化验证。", '',
        '97档仍有明显尾部：hanging_mug的3/4阶段RMSE约0.0190，G50约0.00441；111档在该状态更高（约0.0275）。因此不应直接把97档作为所有plan固定预算，也不应假设多调用必定更准。', '',
        '速度测量中G50动作循环跨batch稳定在约23.98—24.03ms，但完整plan均值漂移到85.86—92.71ms；同调用的G50 weighted也呈现约5.5%的完整plan差异。这些小幅端到端差异不能单独归因于mask优化。97档与同batch G50的实测为动作14.52 vs23.99ms、完整plan75.27 vs85.86ms；按逐状态比率均值对应动作延迟降低39.49%、完整plan降低12.33%。', '',
        '下一步优先将weighted124与terminal97作为新增静态闭环候选，用原G50与exchange138作配对锚。修正G50和terminal111暂不优先：前者没有明确质量改善，后者本轮平均与尾部误差均差于97档。若低档闭环可用，再研究世界—动作信号如何逼近这里的plan级选择空间。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    (out / 'COMPLETE.json').write_text(json.dumps(dict(files={n:sha(out/n) for n in ('SUMMARY.json','REPORT_ZH.md')}),indent=2)+'\n')
    print('PER_PLAN_ANALYSIS_COMPLETE', out)


if __name__ == '__main__':
    main()
