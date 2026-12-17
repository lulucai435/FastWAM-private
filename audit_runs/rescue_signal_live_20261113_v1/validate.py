"""CPU-only, frozen-rule validation of completed single-plan interventions."""
from pathlib import Path
import math
import numpy as np

from rescue_common import ROOT, read, write, sha
from explore_candidates import scores


DISCOVERY = ROOT.parent / 'rescue_signal_20261112_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def counts(rows):
    return dict(n=len(rows), positive=sum(r['delta_sr'] > 0 for r in rows),
                harmful=sum(r['delta_sr'] < 0 for r in rows),
                neutral=sum(r['delta_sr'] == 0 for r in rows),
                groups=sorted({r['group'] for r in rows}),
                tasks=sorted({r['task'] for r in rows}))


def rule_metrics(rows, predictions, rule):
    eligible = [r for r in rows if predictions[r['state_id']]['history_valid']]
    abstained = [r for r in rows if not predictions[r['state_id']]['history_valid']]
    selected = [r for r in eligible if predictions[r['state_id']]['decisions'][rule]]
    available, accepted = counts(eligible), counts(selected)
    net = accepted['positive'] - accepted['harmful']
    return dict(
        n=available['n'], positives=available['positive'], harmful_states=available['harmful'],
        neutral_states=available['neutral'], selected=len(selected),
        trigger_rate=fraction(len(selected), len(eligible)),
        trigger_rate_all_states=fraction(len(selected), len(rows)),
        rescued_selected=accepted['positive'], harmful_selected=accepted['harmful'],
        neutral_selected=accepted['neutral'],
        missed_positive_eligible=available['positive'] - accepted['positive'],
        missed_positive_including_abstention=counts(rows)['positive'] - accepted['positive'],
        rescue_recall=fraction(accepted['positive'], available['positive']),
        rescue_precision=fraction(accepted['positive'], len(selected)),
        harmful_trigger_rate=fraction(accepted['harmful'], available['harmful']),
        selected_harm_fraction=fraction(accepted['harmful'], len(selected)),
        selected_neutral_fraction=fraction(accepted['neutral'], len(selected)),
        observed_net_success_difference=net,
        net_difference_per_eligible_state=fraction(net, len(eligible)),
        nominal_current_plan_extra_calls=68 * len(selected),
        observed_selected_episode_call_differences=[
            dict(state_id=r['state_id'], delta_calls=r['high_total_calls'] - r['low_total_calls'])
            for r in selected],
        abstained=counts(abstained), selected_state_ids=[r['state_id'] for r in selected])


def compare_primary(rows, predictions, world, control):
    eligible = [r for r in rows if predictions[r['state_id']]['history_valid']]
    sets = {key: [] for key in ('both', 'world_only', 'nonworld_only', 'neither')}
    for row in eligible:
        d = predictions[row['state_id']]['decisions']
        key = 'both' if d[world] and d[control] else 'world_only' if d[world] else 'nonworld_only' if d[control] else 'neither'
        sets[key].append(row)
    cells = {key: dict(**counts(value), state_ids=[r['state_id'] for r in value],
                      observed_net_success_difference=sum(r['delta_sr'] for r in value))
             for key, value in sets.items()}
    world_n = len(sets['both']) + len(sets['world_only'])
    control_n = len(sets['both']) + len(sets['nonworld_only'])
    return dict(world_rule=world, nonworld_rule=control, world_selected=world_n,
                nonworld_selected=control_n, same_selected_count=world_n == control_n,
                selection_cells=cells,
                world_minus_nonworld_observed_net_difference=(
                    cells['world_only']['observed_net_success_difference'] -
                    cells['nonworld_only']['observed_net_success_difference']),
                inference='Descriptive discordant selections only; different trigger rates are not a matched-budget comparison.')


def evaluate_scope(rows, predictions, frozen):
    eligible = [r for r in rows if predictions[r['state_id']]['history_valid']]
    abstained = [r for r in rows if not predictions[r['state_id']]['history_valid']]
    names = [r['name'] for r in frozen['rules']]
    return dict(
        all_states=counts(rows), eligible=counts(eligible), first_plan_abstention=counts(abstained),
        rules={name: rule_metrics(rows, predictions, name) for name in names},
        primary_comparison=compare_primary(rows, predictions, frozen['primary_world'], frozen['primary_nonworld']),
        per_scene={group: dict(counts=counts([r for r in rows if r['group'] == group]),
                              rules={name: rule_metrics([r for r in rows if r['group'] == group], predictions, name)
                                     for name in names}) for group in sorted({r['group'] for r in rows})},
        by_previous_budget={str(b): dict(counts=counts([r for r in rows if predictions[r['state_id']]['previous_budget'] == b]),
                                        rules={name: rule_metrics([r for r in rows if predictions[r['state_id']]['previous_budget'] == b], predictions, name)
                                               for name in names})
                            for b in sorted({predictions[r['state_id']]['previous_budget'] for r in rows})})


def checked_predictions(states, old_states, frozen):
    snapshot_sha = sha(ROOT / 'SNAPSHOT.json')
    old_snapshot_sha = sha(DISCOVERY / 'SNAPSHOT.json')
    aggregate_path = ROOT / 'features/COMPLETE.json'
    aggregate = read(aggregate_path)
    require(aggregate['states'] == len(states), 'Feature collection state count mismatch')
    require(aggregate['snapshot_sha256'] == snapshot_sha, 'Feature collection snapshot mismatch')
    receipts = aggregate['receipts']
    require(len(receipts) == len(states), 'Missing or extra feature receipts')
    receipt_index = {}
    for path, digest in receipts.items():
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        require(p.name == 'COMPLETE.json', f'Unexpected receipt: {p}')
        require(p.parent.name not in receipt_index, f'Duplicate receipt: {p.parent.name}')
        require(sha(p) == digest, f'Receipt checksum mismatch: {p}')
        receipt_index[p.parent.name] = p
    require(set(receipt_index) == set(states), 'Feature receipt/state IDs differ')
    predictions, replay = {}, []
    for sid, state in states.items():
        require(sid == state['state_id'], f'State ID mismatch: {sid}')
        require((state['index'] == 0) == (state['previous'] is None), f'History/index mismatch: {sid}')
        receipt_path = receipt_index[sid]
        feature_path = ROOT / 'features' / sid / 'FEATURES.npz'
        receipt, saved = read(receipt_path), read(ROOT / 'features' / sid / 'FEATURES_SAVED.json')
        require(receipt['state_id'] == saved['state_id'] == sid, f'Feature metadata state mismatch: {sid}')
        feature_sha = sha(feature_path)
        require(feature_sha == receipt['features_sha256'] == saved['features_sha256'], f'Feature checksum mismatch: {sid}')
        require(sha(receipt_path.parent / 'FEATURES.npz') == feature_sha, f'Indexed/local feature mismatch: {sid}')
        expected_snapshots = {snapshot_sha}
        if sid in old_states:
            expected_snapshots.add(old_snapshot_sha)
            require(state == old_states[sid], f'Discovery state changed before feature reuse: {sid}')
        require(receipt['snapshot_sha256'] in expected_snapshots, f'Feature snapshot mismatch: {sid}')
        require(saved['saved_before_current_suffix'] is True, f'Pre-suffix receipt absent: {sid}')
        require(saved['identical_world_temporal_zero'] is True, f'Temporal zero check absent: {sid}')
        require(saved['history_valid'] == (state['previous'] is not None), f'History validity mismatch: {sid}')
        require(receipt['eager_numeric_gate'] is True, f'Replay gate absent: {sid}')
        rmse, maximum = float(receipt['replay_rmse']), float(receipt['replay_max_abs'])
        require(math.isfinite(rmse) and 0 <= rmse <= .02, f'Replay RMSE exceeds gate: {sid}')
        require(math.isfinite(maximum) and 0 <= maximum <= .25, f'Replay max-abs exceeds gate: {sid}')
        with np.load(feature_path, allow_pickle=False) as feature:
            require(all(np.isfinite(feature[k]).all() for k in feature.files), f'Nonfinite feature: {sid}')
            score = scores(state, feature)
        require((score is not None) == saved['history_valid'], f'Score/history mismatch: {sid}')
        require(score is None or all(math.isfinite(float(v)) for v in score.values()), f'Nonfinite score: {sid}')
        predictions[sid] = dict(group=state['group'], task=state['task'], index=state['index'],
            previous_budget=state['previous_budget'], history_valid=score is not None,
            abstention_reason='first_plan_without_history' if score is None else None,
            scores=score, decisions={r['name']: None if score is None else bool(score[r['signal']] >= r['threshold'])
                                    for r in frozen['rules']},
            feature_sha256=feature_sha, feature_receipt_sha256=sha(receipt_path),
            feature_saved_receipt_sha256=sha(ROOT / 'features' / sid / 'FEATURES_SAVED.json'),
            feature_snapshot_sha256=receipt['snapshot_sha256'])
        replay.append(dict(state_id=sid, rmse=rmse, max_abs=maximum, exact=bool(receipt['exact_replay'])))
    return predictions, dict(mode='eager offline features', deployment_timing=False,
        decision_prefix_calls=33, additional_readout_compute=True,
        rmse_limit=.02, max_abs_limit=.25,
        max_observed_rmse=max((r['rmse'] for r in replay), default=None),
        max_observed_abs=max((r['max_abs'] for r in replay), default=None),
        exact_replay_states=sum(r['exact'] for r in replay), checked_states=len(replay), rows=replay,
        limitation='Tolerant final-action replay gate, not exact feature replay or threshold-robustness proof.')


def percent(value):
    return 'NA' if value is None else f'{100 * value:.1f}%'


def render_report(result, frozen):
    scope = result['scopes']['all_new_states']
    c, e, a = scope['all_states'], scope['eligible'], scope['first_plan_abstention']
    lines = ['# 冻结规则：已完成单 plan 干预验证', '',
        f"排除发现批次后，新配对 {c['n']} 条（正收益 {c['positive']}、负收益 {c['harmful']}、结局不变 {c['neutral']}），来自 {len(c['groups'])} 个场景、{len(c['tasks'])} 个任务。",
        f"历史有效 {e['n']} 条（正 {e['positive']}、负 {e['harmful']}、零 {e['neutral']}）；首 plan 缺少历史而弃权 {a['n']} 条（正 {a['positive']}、负 {a['harmful']}、零 {a['neutral']}）。",
        '正收益 = 同一决策状态由 97 升到 165 后最终失败→成功；负收益 = 成功→失败；零收益只表示最终成功标志不变，不能等同于局部动作没有改善。', '',
        '预测先于读取本批 LABELS.json 保存；沿用原始阈值与计分函数，不重拟合。该顺序是计算隔离，不表示这些结局此前无人查看。发现集旧状态不进入下表。']
    if e['positive'] == 0:
        lines += ['', '本批历史有效状态没有正收益：救回召回率为 NA，不能验证救回能力或宣称世界信号有救回增量。当前只检验误触发、已观察伤害和无最终成功收益的加算。']
    lines += ['', f"主世界规则：`{frozen['primary_world']}`；主非世界对照：`{frozen['primary_nonworld']}`。", '',
              '|范围|规则|有效样本|正/负/零|触发|触发率|救回|伤害|零收益加算|漏正例|救回召回率|',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope_name, value in result['scopes'].items():
        for name, metric in value['rules'].items():
            tag = '**' if name in (frozen['primary_world'], frozen['primary_nonworld']) else ''
            lines.append(f"|{scope_name}|{tag}{name}{tag}|{metric['n']}|{metric['positives']}/{metric['harmful_states']}/{metric['neutral_states']}|{metric['selected']}|{percent(metric['trigger_rate'])}|{metric['rescued_selected']}|{metric['harmful_selected']}|{metric['neutral_selected']}|{metric['missed_positive_eligible']}|{percent(metric['rescue_recall'])}|")
    comparison = scope['primary_comparison']
    lines += ['', f"全部新有效状态上，主世界规则触发 {comparison['world_selected']} 次，非世界对照触发 {comparison['nonworld_selected']} 次。选择率不同不能直接把伤害或命中数差异解释为世界信息增量。", '',
              '|主规则分歧|样本|正收益|负收益|结局不变|', '|---|---:|---:|---:|---:|']
    for key, label in [('both', '两者均加算'), ('world_only', '仅世界加算'), ('nonworld_only', '仅非世界加算'), ('neither', '均不加算')]:
        cell = comparison['selection_cells'][key]
        lines.append(f"|{label}|{cell['n']}|{cell['positive']}|{cell['harmful']}|{cell['neutral']}|")
    lines += ['', '每个已触发状态的当前 plan 名义增量为 68 次层调用；读出特征有额外开销。干预会改变后续轨迹和终止时间，所以完整 episode 的调用差不一定为 68。JSON 保留逐例调用差，不据此计算部署吞吐或整体 SR。',
        '这是已测试状态上的单次干预结果，不是把规则反复在线应用后的 rollout SR；多个位置共享场景和控制轨迹，不能当作独立样本。new_scenes 与 all_new_states 重叠，不能相加；new_tasks 为空时不支持跨任务泛化。',
        '场景按历史结局筛选，救回搜索存在提前停止；guard 尚未完成的位置没有标签，绝不补成零或负例。场景与上一 plan 预算分层、所有冻结候选及逐例预测保存在 JSON 中。',
        '仅把 primary_world / primary_nonworld 当作预先选定的主比较；其它冻结候选为辅助描述，不能看完本批后改选获胜规则。零伤害或零触发也不等于已证明安全、有效。',
        f"数值回放门槛：RMSE ≤ 0.02、max abs ≤ 0.25；本批最大值分别为 {result['replay']['max_observed_rmse']}、{result['replay']['max_observed_abs']}。这是 eager 离线近似回放，不是特征完全一致或阈值鲁棒性证明，也不是部署计时。",
        '本轮不校准阈值、不训练新模型、不报告无正例的 AUC/AP，也不作少场景置信显著性主张。']
    return '\n'.join(lines) + '\n'


def main():
    require(ROOT.resolve() != DISCOVERY.resolve(), 'Cannot validate into the discovery directory')
    frozen = read(DISCOVERY / 'FROZEN_RULES.json')
    require(frozen['discovery_snapshot_sha256'] == sha(DISCOVERY / 'SNAPSHOT.json'), 'Discovery snapshot changed')
    require(sha(ROOT / 'explore_candidates.py') == sha(DISCOVERY / 'explore_candidates.py'), 'Frozen scoring code changed')
    rules = frozen['rules']
    require(len({r['name'] for r in rules}) == len(rules), 'Duplicate frozen rule names')
    require(all(r['history_required'] and math.isfinite(r['threshold']) for r in rules), 'Unexpected frozen rule definition')
    state_rows = read(ROOT / 'STATES.json')['rows']
    states = {r['state_id']: r for r in state_rows}
    require(len(states) == len(state_rows), 'Duplicate current state IDs')
    old_rows = read(DISCOVERY / 'STATES.json')['rows']
    old_states = {r['state_id']: r for r in old_rows}
    old_groups, old_tasks = {r['group'] for r in old_rows}, {r['task'] for r in old_rows}
    predictions, replay = checked_predictions(states, old_states, frozen)
    provenance = dict(rules_path=str(DISCOVERY / 'FROZEN_RULES.json'),
        rules_sha256=sha(DISCOVERY / 'FROZEN_RULES.json'),
        scoring_code_sha256=sha(ROOT / 'explore_candidates.py'),
        validation_code_sha256=sha(Path(__file__)), snapshot_sha256=sha(ROOT / 'SNAPSHOT.json'),
        states_sha256=sha(ROOT / 'STATES.json'), feature_collection_sha256=sha(ROOT / 'features/COMPLETE.json'),
        discovery_states_sha256=sha(DISCOVERY / 'STATES.json'),
        discovery_snapshot_sha256=frozen['discovery_snapshot_sha256'])
    prediction_path = ROOT / 'results/FROZEN_PREDICTIONS.json'
    write(prediction_path, dict(provenance=provenance, saved_before_loading_labels=True, rows=predictions))
    # No label file has been opened before decisions and scores are persisted.
    labels = read(ROOT / 'LABELS.json')['rows']
    require(len({r['state_id'] for r in labels}) == len(labels), 'Duplicate label state IDs')
    require({r['state_id'] for r in labels} == set(states), 'Missing or extra labels/features')
    for row in labels:
        state = states[row['state_id']]
        require(all(row[k] == state[k] for k in ('group', 'task', 'index')), f'Label/state mismatch: {row["state_id"]}')
        require(row['extra_high_steps'] == [row['index']], f'Not a single-plan intervention: {row["state_id"]}')
        require(row['current_inputs_equal'] and row['preceding_inputs_actions_budgets_equal'], 'Causal prefix not matched')
        require(row['delta_sr'] in (-1, 0, 1), 'Invalid success difference')
        require(row['delta_sr'] == int(row['high_success']) - int(row['low_success']), 'Label success difference mismatch')
    new_rows = [r for r in labels if r['state_id'] not in old_states]
    scopes = dict(all_new_states=new_rows,
                  new_scenes=[r for r in new_rows if r['group'] not in old_groups],
                  new_tasks=[r for r in new_rows if r['task'] not in old_tasks])
    snapshot = read(ROOT / 'SNAPSHOT.json')
    result = dict(provenance=dict(provenance, labels_sha256=sha(ROOT / 'LABELS.json'),
                                 predictions_sha256=sha(prediction_path)),
        frozen_rules=frozen, snapshot=snapshot, replay=replay,
        discovery_rows_excluded=sorted(set(states) & set(old_states)),
        new_state_ids=[r['state_id'] for r in new_rows],
        scopes={key: evaluate_scope(rows, predictions, frozen) for key, rows in scopes.items()},
        interpretation='Observed single-plan selected-state outcomes; not deployed whole-rollout SR. No refitting.',
        null_metrics='Undefined denominators return null, including rescue recall when there are no positives.',
        uncertainty='Few outcome-selected scenes and shared trajectories; no independent-state confidence claims.')
    write(ROOT / 'results/VALIDATION.json', result)
    report_path = ROOT / 'results/REPORT_ZH.md'
    report_path.write_text(render_report(result, frozen))
    write(ROOT / 'results/COMPLETE.json', dict(
        validation_sha256=sha(ROOT / 'results/VALIDATION.json'),
        predictions_sha256=sha(prediction_path), report_sha256=sha(report_path),
        rules_sha256=provenance['rules_sha256'], snapshot_sha256=provenance['snapshot_sha256'],
        states=len(states), new_states=len(new_rows), cpu_only=True))
    print('FROZEN_VALIDATION_COMPLETE', len(new_rows), 'new single-plan states', flush=True)


if __name__ == '__main__':
    main()
