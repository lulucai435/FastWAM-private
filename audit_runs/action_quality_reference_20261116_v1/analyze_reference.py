"""Frozen v4 quality, compared with an unlabelled previous-plan reference.

All 42 paired states and 32 ordinary candidates remain in the frozen LOSO
training procedure. Only history states have a causal reference for evaluation.
"""
import argparse
import csv
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
V4_ROOT = ROOT.parent / 'action_quality_gate_20261116_v4'
sys.path.insert(0, str(V4_ROOT))
spec = importlib.util.spec_from_file_location('frozen_reference_quality_v4', V4_ROOT / 'analyze_v4.py')
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
v2 = v4.v2
read, write, sha = v4.read, v4.write, v4.sha
FAMILIES, PRIMARY_FAMILY, EPS = v4.FAMILIES, v4.PRIMARY_FAMILY, v4.EPS


def action_sha(action):
    return hashlib.sha256(np.ascontiguousarray(action, dtype=np.float32).tobytes()).hexdigest()


def load_references(path, data):
    """Check the independently audited reference/source binding; no labels read."""
    document = read(path)
    cases = document['rows']
    by_id = {r['state_id']: r for r in cases}
    history = {r['state_id']: r for r in data['rows'] if r['index'] > 0}
    if len(by_id) != len(cases) or set(by_id) != set(history):
        raise ValueError('Reference coverage must equal the unique history states')
    references = {}
    row_indices = {r['state_id']: i for i, r in enumerate(data['rows'])}
    for state_id, case in by_id.items():
        row = history[state_id]
        if any(case[k] != row[k] for k in ('group', 'task', 'scene', 'index')):
            raise ValueError(('Wrong current-state reference binding', state_id))
        if case['current97_action_sha256'] != row['low']['action_sha256']:
            raise ValueError(('Wrong actual97 source binding', state_id))
        action = np.asarray(case['reference_action'], dtype=np.float32)
        if action.shape != (8, 14) or not np.isfinite(action).all():
            raise ValueError(('Invalid reference action', state_id))
        if action_sha(action) != case['reference_action_sha256']:
            raise ValueError(('Reference action hash mismatch', state_id))
        previous = case['previous']
        if previous['plan_index'] != row['index'] - 1:
            raise ValueError(('Reference is not immediate previous plan', state_id))
        if document['source_files'].get(previous['input_path']) != previous['input_sha256']:
            raise ValueError(('Previous input not source-pinned', state_id))
        if sha(previous['input_path']) != previous['input_sha256']:
            raise ValueError(('Previous input changed', state_id))
        with np.load(previous['input_path'], allow_pickle=False) as arrays:
            previous_action = np.ascontiguousarray(arrays['action'], dtype=np.float32)
        if previous_action.shape != (32, 14) or action_sha(previous_action) != previous['action_sha256']:
            raise ValueError(('Previous source action mismatch', state_id))
        if not np.array_equal(action, previous_action[8:16]):
            raise ValueError(('Reference is not previous source action[8:16]', state_id))
        if action_sha(data['low']['action'][row_indices[state_id]]) != case['current97_first8_sha256']:
            raise ValueError(('Current feature action mismatch', state_id))
        if case['reference_has_observed_quality_label'] or case['reference_for_training']:
            raise ValueError(('Reference must be unlabelled and excluded from training', state_id))
        references[state_id] = action.reshape(-1).astype(np.float64)
    return references, by_id, document


def reference_modalities(data, indices, references):
    """Both actions use the CURRENT state, prefix and world encoding."""
    result = v2.slice_modalities(data['low'], indices)
    result['action'] = np.stack([references[data['rows'][i]['state_id']] for i in indices])
    return result


def acquire_reference(q_current, q_reference):
    current, reference = np.asarray(q_current), np.asarray(q_reference)
    if current.shape != reference.shape or not np.isfinite(current).all() or not np.isfinite(reference).all():
        raise ValueError('Acquisition requires finite, aligned current/reference quality')
    return current - reference < -EPS


def select_after_acquisition(acquired, preference):
    acquired = np.asarray(acquired, dtype=bool)
    selected = np.zeros(acquired.shape, dtype=bool)
    # The unacquired high preference is never consulted by the decision.
    selected[acquired] = np.asarray(preference)[acquired] > .5 + EPS
    return selected


def fit_fold(data, references, held_out, family, benchmark=False):
    # Exact v4 augmented/rms_pair training; do not filter p0 before fitting.
    candidates, labels, groups, train, test, supp_train, supp_test = v4.training_candidates(data, held_out)
    kernel = v2.FullKernel().fit(candidates, family)
    positions = np.array([j for j, i in enumerate(train)
        if data['rows'][i]['low_success'] != data['rows'][i]['high_success']], dtype=int)
    pairs = np.column_stack((positions, positions + len(train)))
    model = v4.PairedKernelLogistic().fit(kernel.transform(candidates), labels, groups, pairs,
                                        variant='rms_pair', pair_weight=1.)
    # Preserve the original v4 test batch for strict numerical identity.
    test_low = v2.combine_modalities(v2.slice_modalities(data['low'], test),
                                     v2.slice_modalities(data['supplement'], supp_test))
    low_gram = kernel.transform(test_low)
    low, low_logit = model.predict(low_gram), model.predict_logit(low_gram)
    reference_test = np.array([i for i in test if data['rows'][i]['state_id'] in references], dtype=int)
    reference, reference_logit = np.empty(0), np.empty(0)
    acquired = np.empty(0, dtype=bool)
    timing = {}
    if len(reference_test):
        reference_input = reference_modalities(data, reference_test, references)
        gram = kernel.transform(reference_input)
        reference, reference_logit = model.predict(gram), model.predict_logit(gram)
        local = np.searchsorted(test, reference_test)
        # This point precedes paid_ranker and any held-out high feature access.
        acquired = acquire_reference(low[local], reference)
        if benchmark:
            one = v2.slice_modalities(data['low'], [reference_test[0]])
            one_reference = reference_modalities(data, [reference_test[0]], references)
            def score_current_and_reference():
                return acquire_reference(model.predict(kernel.transform(one)),
                                         model.predict(kernel.transform(one_reference)))
            timing['current_and_reference_acquisition'] = v2.benchmark_head(score_current_and_reference)
    preference, ranking, discordant, rank_timing = v4.paid_ranker(data, train, test, family, benchmark)
    if rank_timing is not None:
        timing['paid_pair_ranking'] = rank_timing
    info = dict(held_out_group=held_out, training_groups=np.unique(groups).tolist(),
        acquisition_training_pair_state_indices=train.tolist(),
        acquisition_training_supplement_indices=supp_train.tolist(),
        acquisition_training_candidates=len(groups), test_pair_state_indices=test.tolist(),
        test_supplement_indices=supp_test.tolist(), reference_test_state_indices=reference_test.tolist(),
        quality_pair_candidate_indices=pairs.tolist(), quality_pair_state_indices=train[positions].tolist(),
        acquisition=dict(preprocessing=kernel.info(), fit=model.fit_info,
                         pair_energy=v4.pair_energy_diagnostic(kernel, candidates, pairs, model, groups)),
        ranking_training_state_indices=discordant.tolist(), ranking=ranking,
        reference_training_rows=0, reference_outcome_labels=0, cpu_single_sample_timing=timing)
    return dict(test=test, supp_test=supp_test, low=low[:len(test)], ordinary=low[len(test):],
        low_logit=low_logit[:len(test)], reference_test=reference_test, reference=reference,
        reference_logit=reference_logit, acquired=acquired, preference=preference, info=info)


def cross_validate(data, references, family):
    n, ns = len(data['rows']), len(data['ordinary'])
    result = {key: np.full(n, np.nan) for key in ('low', 'low_logit', 'preference', 'reference', 'reference_logit')}
    result.update(ordinary=np.full(ns, np.nan), acquired=np.zeros(n, dtype=bool), folds=[])
    groups = sorted({r['group'] for r in data['rows'] + data['ordinary']})
    timed = False
    for held_out in groups:
        has_reference = any(r['group'] == held_out and r['state_id'] in references for r in data['rows'])
        fold = fit_fold(data, references, held_out, family, benchmark=has_reference and not timed)
        timed |= has_reference
        for key in ('low', 'low_logit', 'preference'):
            result[key][fold['test']] = fold[key]
        for key in ('reference', 'reference_logit', 'acquired'):
            result[key][fold['reference_test']] = fold[key]
        result['ordinary'][fold['supp_test']] = fold['ordinary']
        result['folds'].append(fold['info'])
    for key in ('low', 'low_logit', 'preference', 'ordinary'):
        if not np.isfinite(result[key]).all():
            raise ValueError(('Incomplete unchanged v4 predictions', key))
    mask = np.array([r['state_id'] in references for r in data['rows']])
    for key in ('reference', 'reference_logit'):
        if not np.isfinite(result[key][mask]).all() or np.isfinite(result[key][~mask]).any():
            raise ValueError(('Invalid history-only reference coverage', key))
    return result


def compare_frozen(rows, ordinary, family, cv, path=V4_ROOT/'results_augmented/PREDICTIONS.json'):
    expected = {(r['dataset'], r['state_id']): r for r in read(path)
                if r['family'] == family and r['variant'] == 'rms_pair'}
    comparisons = {}
    for key, dataset, source_rows, stored_key in (
            ('low', 'paired', rows, 'low_quality'),
            ('low_logit', 'paired', rows, 'low_logit'),
            ('preference', 'paired', rows, 'paid_pair_preference_offline'),
            ('ordinary', 'ordinary', ordinary, 'low_quality')):
        target = np.array([expected[(dataset, r['state_id'])][stored_key] for r in source_rows])
        error = float(np.max(np.abs(target-cv[key]))) if len(target) else 0.
        if not np.allclose(target, cv[key], atol=1e-12, rtol=0.):
            raise AssertionError(('Frozen v4 identity failed', family, key, error))
        comparisons[key] = dict(rows=len(target), max_absolute_difference=error)
    return dict(unchanged=True, tolerance=1e-12, predictions_sha256=sha(path), comparisons=comparisons)


def evaluate(rows, current, reference, preference, old):
    preference = np.asarray(preference)
    acquired = acquire_reference(current, reference)
    selected = select_after_acquisition(acquired, preference)
    result = old.summarize_choice(rows, acquired, selected)
    low = np.array([r['low_success'] for r in rows], dtype=bool)
    high = np.array([r['high_success'] for r in rows], dtype=bool)
    margin = np.asarray(current)-np.asarray(reference)
    result.update(acquire_operator='q97-qreference < -1e-12', margin_threshold=-EPS,
        select_high_operator='paid pair preference > 0.5+1e-12',
        rescue_states_acquired=int((acquired & ~low & high).sum()),
        rescue_states_missed_before_ranking=int((~acquired & ~low & high).sum()),
        acquired_rescue_states_rejected_by_ranker=int((acquired & ~selected & ~low & high).sum()),
        margin=dict(minimum=float(margin.min()), median=float(np.median(margin)), maximum=float(margin.max()),
                    median_absolute=float(np.median(np.abs(margin))), ties=int((np.abs(margin)<=EPS).sum())),
        random_force_high_expected=old.random_expected(rows, int(acquired.sum())),
        random_acquire_same_ranker_expected=old.random_expected(rows, int(acquired.sum()), preference>.5+EPS))
    return result


def choose_rollout_candidate(models):
    eligible = [f for f in v2.CANDIDATE_PRIORITY if models[f]['eligible_for_new_rollout']]
    return dict(selected_family=eligible[0] if eligible else None, eligible_families=eligible,
        priority=list(v2.CANDIDATE_PRIORITY), required_training='frozen augmented/rms_pair',
        rule='history net rescue > 0 and history mean action blocks < 165',
        status='exploratory development shortlist; fresh closed-loop validation required')


def analyze(paired_root=v2.PAIRED_ROOT, supplement_root=v4.V2_ROOT,
            reference_path=ROOT/'REFERENCE_CASES.json', output=ROOT/'results'):
    data = v4.load_data(paired_root, supplement_root)
    references, reference_cases, reference_document = load_references(reference_path, data)
    rows, ordinary = data['rows'], data['ordinary']
    history = np.array([r['state_id'] in references for r in rows])
    hrows = [r for r, take in zip(rows, history) if take]
    old = v2.old_module(Path(paired_root))
    none = np.zeros(len(hrows), dtype=bool)
    results = dict(scope='retrospective history-state development probe; not rollout SR or physical speed',
        controlled_change='Only acquisition: compare current97 quality with unlabelled previous-plan remaining8 under current context',
        training=dict(paired_states=len(rows), ordinary_candidates=len(ordinary), candidate_labels=2*len(rows)+len(ordinary),
                      variant='augmented/rms_pair', l2=.1, pair_weight=1., reference_labels=0),
        history_states=len(hrows), first_plans_excluded=int((~history).sum()),
        primary_family=PRIMARY_FAMILY, source_hashes=dict(analysis=sha(__file__), reference_cases=sha(reference_path),
            frozen_v4_analysis=sha(V4_ROOT/'analyze_v4.py'), frozen_pair_quality=sha(V4_ROOT/'pair_quality.py')),
        reference_audit_summary=reference_document['summary'], models={},
        baselines=dict(always97=old.summarize_choice(hrows, none, none),
                       always165_direct=old.summarize_choice(hrows, none, ~none, direct=True)))
    predictions = []
    for family in FAMILIES:
        started = time.perf_counter()
        cv = cross_validate(data, references, family)
        identity = compare_frozen(rows, ordinary, family, cv)
        current, reference, preference = cv['low'][history], cv['reference'][history], cv['preference'][history]
        main = evaluate(hrows, current, reference, preference, old)
        subgroups = {}
        for name, mask in (
                ('prefix_all97', np.array([not reference_cases[r['state_id']]['prefix_has_high'] for r in hrows])),
                ('prefix_contains165', np.array([reference_cases[r['state_id']]['prefix_has_high'] for r in hrows])),
                ('previous97', np.array([reference_cases[r['state_id']]['previous']['budget']==97 for r in hrows])),
                ('previous165', np.array([reference_cases[r['state_id']]['previous']['budget']==165 for r in hrows]))):
            if mask.any():
                subgroups[name] = evaluate([r for r,take in zip(hrows,mask) if take], current[mask], reference[mask], preference[mask], old)
        gate = bool(main['net_rescue']>0 and main['mean_action_blocks']<165)
        results['models'][family] = dict(history=main, subgroups=subgroups,
            absolute_v4_gate=v2.evaluate(hrows, current, preference, .5, old),
            frozen_v4_identity=identity, folds=cv['folds'], eligible_for_new_rollout=gate,
            online_ready=False, fit_and_oof_wall_s=time.perf_counter()-started)
        selected = select_after_acquisition(cv['acquired'], cv['preference'])
        for i, row in enumerate(rows):
            if not history[i]:
                continue
            ref = reference_cases[row['state_id']]
            predictions.append(dict(state_id=row['state_id'], group=row['group'], task=row['task'],
                scene=row['scene'], index=row['index'], family=family, low_success=row['low_success'],
                high_success=row['high_success'], delta_sr=row['delta_sr'], low_quality=float(cv['low'][i]),
                reference_quality=float(cv['reference'][i]), quality_margin=float(cv['low'][i]-cv['reference'][i]),
                low_logit=float(cv['low_logit'][i]), reference_logit=float(cv['reference_logit'][i]),
                reference_has_current_state_label=False, reference_action_sha256=ref['reference_action_sha256'],
                previous_plan_index=ref['previous']['plan_index'], previous_budget=ref['previous']['budget'],
                prefix_has_high=ref['prefix_has_high'], acquired=bool(cv['acquired'][i]),
                selected_high=bool(selected[i]), paid_pair_preference_offline=float(cv['preference'][i]),
                paid_pair_preference_used=float(cv['preference'][i]) if cv['acquired'][i] else None,
                hypothetical_action_blocks=232 if cv['acquired'][i] else 97))
        print('REFERENCE_FAMILY_COMPLETE', family, main['rescue'], main['harm'], main['mean_action_blocks'], flush=True)
    results['primary_conclusion'] = dict(family=PRIMARY_FAMILY,
        can_advance_to_new_rollout=results['models'][PRIMARY_FAMILY]['eligible_for_new_rollout'],
        history_only=True, closed_loop_still_required=True, physical_latency_still_required=True)
    results['rollout_candidate_selection'] = choose_rollout_candidate(results['models'])
    output = Path(output)
    write(output/'RESULTS.json', results)
    write(output/'PREDICTIONS.json', predictions)
    with (output/'PREDICTIONS.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    report = ['# 当前动作对旧计划剩余段的相对质量：离线参考探针', '',
        f'完整保留 {len(rows)} 对配对状态和 {len(ordinary)} 个普通候选训练，重现 v4 augmented/rms_pair；仅 {len(hrows)} 个后续plan有真实参考动作。首plan不参与本轮收益。', '',
        '在同一当前状态下评分新97动作前8步和上一计划第9–16步。q97−q参考 < −1e−12才获取165，付费后仍由冻结独立ranker选择；所有获取均按累计232 block计费。旧计划剩余动作没有当前状态标签，也未进入训练。', '',
        '|输入|获取165|选165|救回/伤害|净救回|平均block|旧绝对门救回/伤害|随机获取同ranker期望净救回|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for family,m in results['models'].items():
        s=m['history']; c=m['absolute_v4_gate']; random=s['random_acquire_same_ranker_expected']
        report.append(f"|{family}|{s['acquisitions']}|{s['selected_high']}|{s['rescue']}/{s['harm']}|{s['net_rescue']}|{s['mean_action_blocks']:.2f}|{c['rescue']}/{c['harm']}|{random['expected_net_rescue']:.3f}|")
    report += ['', f"固定主模型world通过：{results['primary_conclusion']['can_advance_to_new_rollout']}；固定探索候选：{results['rollout_candidate_selection']['selected_family']}。", '',
        '这是已反复用于开发的保存状态分析，不是新rollout成功率或真实速度。参考本身可能较差；训练97/165差异不保证可推广到旧计划与新计划的质量差异。不能把参考较差等价于当前97足够好，也不能把相对质量解释成已校准的升级收益。', '',
        '同一训练fold的全部42个当前q97、32个普通候选q和付费ranker均逐项与冻结v4核对。首plan没有伪造参考。历史包含曾用165的前缀，prefix全97与含165、previous97与previous165分层见RESULTS.json。', '',
        '候选筛查固定为history净救回>0且平均block<165；world→prefix→phase顺序不随结果改变。CPU两次质量评分计时单列，不能替代完整模型延迟。']
    (output/'REPORT_ZH.md').write_text('\n'.join(report)+'\n')
    print('REFERENCE_ANALYSIS_COMPLETE', len(hrows), str(output), flush=True)
    return results


def verify_manifest():
    files = read(ROOT/'MANIFEST.json')['files']
    for required in (Path(__file__).resolve(), V4_ROOT/'analyze_v4.py', V4_ROOT/'pair_quality.py',
                     ROOT/'REFERENCE_CASES.json', V4_ROOT/'results_augmented/PREDICTIONS.json'):
        if str(required) not in files:
            raise ValueError(('Dependency not sealed', str(required)))
    for source,digest in files.items():
        if sha(source)!=digest:
            raise ValueError(('Sealed dependency changed', source))
    print('REFERENCE_MANIFEST_VERIFIED', len(files), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--paired-root', type=Path, default=v2.PAIRED_ROOT)
    parser.add_argument('--supplement-root', type=Path, default=v4.V2_ROOT)
    parser.add_argument('--reference-cases', type=Path, default=ROOT/'REFERENCE_CASES.json')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args=parser.parse_args()
    verify_manifest()
    analyze(args.paired_root, args.supplement_root, args.reference_cases, args.output)
