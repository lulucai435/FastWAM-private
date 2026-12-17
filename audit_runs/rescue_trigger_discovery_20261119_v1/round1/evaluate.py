"""CPU exploration of pre-decision signals; independent interventions, not policy SR."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def scene_weights(groups):
    counts = Counter(groups)
    return np.array([1.0 / counts[g] for g in groups])


def quantized(name, value):
    if value is None or not np.isfinite(value):
        return np.nan
    if name == 'plan_number1':
        return float(value)
    # Do not turn sub-micron simulation jitter into a geometric signal.
    resolution = 1e-4 if name.endswith(('_m', '_rad')) else 1e-3
    return float(np.round(float(value) / resolution) * resolution)


def select_rule(rows, names, cost=0.05):
    """Fit one threshold on TRAINING scenes only, allowing explicit abstention.

    Each scene has equal total training weight. The cost is a screening
    regularizer (one false/unhelpful upgrade costs 0.05 of a rescue), not a
    measured latency conversion. At least two training scenes must be selected.
    """
    y = np.array([r['label'] for r in rows], dtype=float)
    groups = [r['scene_key'] for r in rows]
    w = scene_weights(groups)
    best_key = (0.0, 0.0)
    best = dict(kind='abstain', train_utility=0.0, cost=cost)
    for name in sorted(names):
        x = np.array([quantized(name, r['features'].get(name)) for r in rows], dtype=float)
        values = np.unique(x[np.isfinite(x)])
        if len(values) < 2:
            continue
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            for direction in ('le', 'ge'):
                chosen = np.isfinite(x) & ((x <= threshold) if direction == 'le' else (x >= threshold))
                if len({g for g, yes in zip(groups, chosen) if yes}) < 2:
                    continue
                utility = float(np.sum(w[chosen] * (y[chosen] - cost)))
                key = (round(utility, 12), -float(np.sum(w[chosen])))
                if key > best_key:
                    best_key = key
                    best = dict(kind='threshold', feature=name, direction=direction,
                                threshold=float(threshold), train_utility=utility, cost=cost)
    return best


def apply_rule(rule, features):
    if rule['kind'] == 'abstain':
        return False
    x = quantized(rule['feature'], features.get(rule['feature']))
    if not np.isfinite(x):
        return False
    return bool(x <= rule['threshold'] if rule['direction'] == 'le' else x >= rule['threshold'])


def describe_predictions(rows, chosen):
    selected = [r for r, yes in zip(rows, chosen) if yes]
    label_counts = Counter(r['label'] for r in selected)
    total_labels = Counter(r['label'] for r in rows)
    groups = sorted({r['scene_key'] for r in rows})
    by_scene = []
    for group in groups:
        ix = [i for i, r in enumerate(rows) if r['scene_key'] == group]
        k = sum(bool(chosen[i]) for i in ix)
        gain = sum(rows[i]['label'] for i in ix if chosen[i])
        random_gain = k * sum(rows[i]['label'] for i in ix) / len(ix)
        by_scene.append(dict(scene_key=group, candidates=len(ix), selected=k,
                             net_gain=gain, matched_random_expected_gain=random_gain))
    return dict(candidates=len(rows), scenes=len(groups), selected=len(selected),
                rescues=label_counts[1], harms=label_counts[-1], neutral=label_counts[0],
                available_rescues=total_labels[1], available_harms=total_labels[-1],
                rescued_scenes=len({r['scene_key'] for r in selected if r['label'] == 1}),
                harmed_scenes=len({r['scene_key'] for r in selected if r['label'] == -1}),
                independent_intervention_net_gain=label_counts[1]-label_counts[-1],
                global_matched_count_random_expected_gain=(len(selected)*sum(r['label'] for r in rows)/len(rows)
                                                          if rows else 0),
                scene_matched_count_random_expected_gain=sum(x['matched_random_expected_gain'] for x in by_scene),
                by_scene=by_scene)


def grouped_evaluate(rows, names, group_field='scene_key', cost=0.05):
    predictions = [False] * len(rows)
    folds = []
    for group in sorted({r[group_field] for r in rows}):
        train = [r for r in rows if r[group_field] != group]
        test_ix = [i for i, r in enumerate(rows) if r[group_field] == group]
        assert not ({r['scene_key'] for r in train} & {rows[i]['scene_key'] for i in test_ix})
        rule = select_rule(train, names, cost=cost)
        for i in test_ix:
            predictions[i] = apply_rule(rule, rows[i]['features'])
        folds.append(dict(held_out=group, train_scene_count=len({r['scene_key'] for r in train}),
                          test_pair_ids=[rows[i]['pair_id'] for i in test_ix], rule=rule))
    return dict(summary=describe_predictions(rows, predictions),
                selected_pair_ids=[r['pair_id'] for r, yes in zip(rows, predictions) if yes], folds=folds)


def feature_summary(rows, names):
    result = {}
    for name in sorted(names):
        groups = {}
        for label, title in ((1, 'rescue'), (-1, 'harm'), (0, 'neutral')):
            values = [r['features'].get(name) for r in rows if r['label'] == label]
            values = [float(x) for x in values if x is not None and np.isfinite(x)]
            groups[title] = dict(n=len(values), median=float(np.median(values)) if values else None,
                                 minimum=min(values) if values else None, maximum=max(values) if values else None)
        result[name] = groups
    return result


def count_rows(rows):
    return dict(pairs=len(rows), scenes=len({r['scene_key'] for r in rows}),
                tasks=sorted({r['task'] for r in rows}), labels=dict(Counter(str(r['label']) for r in rows)))


def causal_feature_check(control, index, extract):
    """Current and future action outputs/outcomes must not affect features."""
    import copy
    a = extract(control['plans'], index)
    changed = copy.deepcopy(control['plans'])
    for p in changed[index:]:
        if 'action' in p:
            p['action'] = np.full(np.asarray(p['action']).shape, 12345.0).tolist()
        p['budget'] = 165
        p['action_sha256'] = 'MUTATED_FOR_CAUSAL_TEST'
    b = extract(changed, index)
    assert a == b, 'Features depend on current/future action or chosen budget'
    c = extract(copy.deepcopy(control['plans'][:index+1]), index)
    assert a == c, 'Features depend on future states'


def main():
    from build_pairs import collect_pairs
    from features import extract_features, FEATURE_GROUPS, METADATA

    pairs, audit = collect_pairs()
    cache = {}
    for row in pairs:
        path = row['control_path']
        if path not in cache:
            cache[path] = read(path)
        row.setdefault('pair_id', hashlib.sha256((row['scene_key']+str(row['high_indices0'])).encode()).hexdigest()[:16])
        features = extract_features(cache[path]['plans'], row['plan_index0'])
        features['plan_number1'] = float(row['plan_index0']+1)
        row['features'] = features
    single = [r for r in pairs if len(r['high_indices0']) == 1]
    later = [r for r in single if r['plan_index0'] > 0]
    physical = [r for r in later if r['has_physics']]
    for row in later:
        causal_feature_check(cache[row['control_path']], row['plan_index0'], extract_features)

    names = sorted({name for r in physical for name in r['features']})
    excluded = set(METADATA.get('exclude_from_prediction', []))
    groups = {name: [n for n in values if n not in excluded] for name, values in FEATURE_GROUPS.items()}
    # Command-consistency is diagnostic, not actual robot tracking error.
    all_predictive = sorted({n for ns in groups.values() for n in ns})
    groups = {'plan_position': ['plan_number1'], **groups,
              'all_signals_without_plan_index': all_predictive,
              'all_signals_with_plan_index': all_predictive+['plan_number1']}
    evaluations = {}
    for name, feature_names in groups.items():
        evaluations[name] = dict(
            features=feature_names,
            leave_scene_out=grouped_evaluate(physical, feature_names),
            leave_task_out=grouped_evaluate(physical, feature_names, group_field='task'),
            full_data_descriptive_rule=select_rule(physical, feature_names))
    history_names = groups.get('history_proprio', [])
    history_expanded = grouped_evaluate(later, history_names) if history_names else None
    sensitivity = {str(cost): grouped_evaluate(physical, all_predictive, cost=cost)
                   for cost in (0.0, 0.1)}

    protocol = dict(
        status='completed_cpu_retrospective_exploration',
        label='success(one165_then97)-success(all97), in {-1,0,+1}',
        primary='Single165 intervention, index>0, previous budgets all97, physical observations available',
        exclusions='Cold-start and multi-plan upgrades retained separately; no conversion to independent per-plan labels',
        source_selection='Historical cohorts/windows already inspected; these are development data, not a new blind test',
        feature_availability='Current proprio/privileged physical state and PAST planned actions only; no current97/165 output',
        fitter='One univariate threshold, feature and threshold selected on training scenes; explicit abstention',
        objective='Equal-scene-weighted sum(label-0.05) at selected points; >=2 selected training scenes',
        threshold_penalty='0.05 is an exploratory regularizer, not measured latency; 0 and 0.1 sensitivity retained',
        numeric_resolution='Predictors quantized to 0.1 mm / 0.0001 rad, other continuous features to 0.001; command consistency excluded',
        grouping='Complete canonical scene held out; task-held-out stress test also retained',
        interpretation='Selected points are independent counterfactual single-upgrade interventions; do not add them into rollout SR',
        deployment='No new GPU inference/rollout, no actual deployed controller or measured speedup',
        alternatives='Plan-number threshold gets exactly the same training and grouping; matched-count random expectations included',
        metadata=METADATA)
    summary = dict(protocol=protocol, source_audit=audit,
                   cohorts=dict(all_windows=count_rows(pairs), single=count_rows(single),
                                single_later=count_rows(later), physical_single_later=count_rows(physical)),
                   feature_groups=groups, evaluations=evaluations,
                   history_expanded=history_expanded, regularization_sensitivity=sensitivity,
                   feature_label_distributions=feature_summary(physical, names),
                   causal_feature_checks_passed=len(later))
    write(ROOT/'PROTOCOL.json', protocol)
    write(ROOT/'PAIRS.json', pairs)
    write(ROOT/'RESULTS.json', summary)
    with (ROOT/'CANDIDATE_STATES.csv').open('w', newline='') as f:
        fields = ['pair_id','source_root','task','scene_key','plan_number1','label','baseline_success',
                  'intervention_success','control_path','intervention_path']+names
        fields = list(dict.fromkeys(fields))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in physical:
            writer.writerow({**{k:r.get(k) for k in fields if k not in names}, **r['features']})
    lines = ['# 预算升级触发信号：已有干预数据的CPU探索', '',
             '本轮不运行新GPU推理；只使用选预算之前已有的信息。物理位置是模拟器特权信息，尚不是WAM读出。', '',
             '## 样本与标签', '',
             '|集合|干预点|独立场景|救回|伤害|同成败|', '|---|---:|---:|---:|---:|---:|']
    for key, value in summary['cohorts'].items():
        counts=value['labels']
        lines.append(f"|{key}|{value['pairs']}|{value['scenes']}|{counts.get('1',0)}|{counts.get('-1',0)}|{counts.get('0',0)}|")
    lines += ['', '首plan、单次升级与连续窗口分开。相同场景和实际升级序列去重；完整初始场景作为留出单位。', '',
              '## 完整场景留出：训练时选择一个特征及阈值', '',
              '|特征组|选中点数|救回|伤害|净干预收益|场景内同数量随机期望|',
              '|---|---:|---:|---:|---:|---:|']
    for name,result in evaluations.items():
        s=result['leave_scene_out']['summary']
        lines.append(f"|{name}|{s['selected']}|{s['rescues']}|{s['harms']}|{s['independent_intervention_net_gain']}|{s['scene_matched_count_random_expected_gain']:.3f}|")
    lines += ['', '上表是已有独立单次干预的选择结果，不是执行一个新策略得到的SR。一次rollout中选多个点会改变后续轨迹，不能直接相加。', '',
              '## 整任务留出', '', '|特征组|选中|救回|伤害|', '|---|---:|---:|---:|']
    for name,result in evaluations.items():
        s=result['leave_task_out']['summary']
        lines.append(f"|{name}|{s['selected']}|{s['rescues']}|{s['harms']}|")
    lines += ['', '## 必须保留的测量边界', '',
              '- proprio的手臂关节值来自drive target；与上个已执行命令的一致性不是实际跟踪误差。',
              '- 旧动作与proprio使用不同标准化统计，分别反归一化后才比较。',
              '- 接触列表是候选接触，不能直接等同于受力接触或稳定抓持。',
              '- 只有历史计划可免费使用；当前完整97动作未进入特征，不产生先97再165的隐性开销。',
              '- 特征/阈值只在训练场景内选择，但分析方案仍属于已知历史数据上的探索；新场景前瞻测试不可省略。',
              f"- 已通过{len(later)}个状态的因果不变性检查：修改当前/未来动作、删除未来状态，不改变特征。", '',
              '完整阈值、每折训练记录、逐点来源与特征见RESULTS.json、PAIRS.json、CANDIDATE_STATES.csv。']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    manifests = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(ROOT.glob('*')) if p.is_file() and p.name != 'MANIFEST.json'}
    write(ROOT/'MANIFEST.json', dict(files=manifests))
    print(json.dumps({'cohorts': summary['cohorts'], 'evaluations': {
        k: {'loso':v['leave_scene_out']['summary'], 'loto':v['leave_task_out']['summary']}
        for k,v in evaluations.items()}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
