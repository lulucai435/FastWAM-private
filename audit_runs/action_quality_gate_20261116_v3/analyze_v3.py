"""Shared actual-candidate quality supervision, with the v2 paid ranker fixed.

Training may use 97 and 165 candidates from training scenes. Acquisition at a
held-out scene only consumes its 97 candidate; high quality is diagnostic and
cannot affect whether acquisition happens. The complete v2 kernel is retained.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
V2_ROOT = ROOT.parent / 'action_quality_gate_20261116_v2'
spec = importlib.util.spec_from_file_location('frozen_quality_v2', V2_ROOT / 'analyze_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
FAMILIES, THRESHOLDS = v2.FAMILIES, v2.THRESHOLDS
PRIMARY_FAMILY, PRIMARY_THRESHOLD, EPS = v2.PRIMARY_FAMILY, v2.PRIMARY_THRESHOLD, v2.EPS
read, write, sha = v2.read, v2.write, v2.sha


def high_modalities(data):
    high = {key: value.copy() for key, value in data['low'].items()}
    high['action'] = data['high_action'].copy()
    return high


def load_data(paired_root=v2.PAIRED_ROOT, supplement_root=None):
    data = v2.load_data(paired_root, supplement_root)
    # Read the recorded high action itself, rather than a replay or a possibly
    # rounded reconstruction from a delta. The v1 loader verifies its SHA.
    high = []
    for row in data['rows']:
        with np.load(Path(paired_root) / 'features' / row['state_id'] / 'FEATURES.npz', allow_pickle=False) as arrays:
            action = np.ascontiguousarray(arrays['source_action165'], dtype=np.float32)
        if action.shape != (32, 14) or hashlib.sha256(action.tobytes()).hexdigest() != row['high']['action_sha256']:
            raise ValueError(('High source action/outcome mismatch', row['state_id']))
        high.append(action[:8].reshape(-1).astype(np.float64))
    data['high_action'] = np.stack(high)
    if not np.array_equal(data['high_action'] - data['low']['action'], data['delta']['action']):
        raise ValueError('Source high actions disagree with fixed pair deltas')
    return data


def training_candidates(data, held_out):
    rows, ordinary = data['rows'], data['ordinary']
    pair_groups = np.asarray([r['group'] for r in rows])
    supp_groups = np.asarray([r['group'] for r in ordinary], dtype=str)
    train, test = np.flatnonzero(pair_groups != held_out), np.flatnonzero(pair_groups == held_out)
    supp_train, supp_test = np.flatnonzero(supp_groups != held_out), np.flatnonzero(supp_groups == held_out)
    paired_low = v2.slice_modalities(data['low'], train)
    paired_high = v2.slice_modalities(high_modalities(data), train)
    candidates = v2.combine_modalities(v2.combine_modalities(paired_low, paired_high),
                                       v2.slice_modalities(data['supplement'], supp_train))
    labels = np.array([rows[i]['low_success'] for i in train] +
                      [rows[i]['high_success'] for i in train] +
                      [ordinary[i]['low_success'] for i in supp_train], dtype=int)
    groups = np.r_[pair_groups[train], pair_groups[train], supp_groups[supp_train]]
    if not len(groups) or held_out in groups:
        raise ValueError('Invalid training groups')
    return candidates, labels, groups, train, test, supp_train, supp_test


def paid_ranker(data, train, test, family, benchmark=False):
    """Same rows, normalization, augmented Gram and fit as frozen v2.fit_fold."""
    rows = data['rows']
    pair_groups = np.asarray([r['group'] for r in rows])
    discordant = np.array([i for i in train if rows[i]['low_success'] != rows[i]['high_success']], dtype=int)
    probability = np.full(len(test), .5)
    timing = None
    if len(discordant):
        train_delta = v2.slice_modalities(data['delta'], discordant)
        kernel = v2.FullKernel().fit(train_delta, family, ranking=True)
        gram = kernel.transform(train_delta)
        augmented_gram = np.block([[gram, -gram], [-gram, gram]])
        labels = np.array([rows[i]['high_success'] for i in discordant], dtype=int)
        model = v2.KernelLogistic().fit(augmented_gram, np.r_[labels, 1 - labels],
                                      np.tile(pair_groups[discordant], 2), intercept=False)
        test_gram = kernel.transform(v2.slice_modalities(data['delta'], test))
        probability = model.predict(np.c_[test_gram, -test_gram])
        swapped = model.predict(np.c_[-test_gram, test_gram])
        if not np.allclose(probability + swapped, 1., atol=1e-12, rtol=0.):
            raise AssertionError('Paid ranker lost swap antisymmetry')
        info = dict(preprocessing=kernel.info(), fit=model.fit_info,
                    swapped_probability_sum_max_error=float(np.max(np.abs(probability + swapped - 1.))) if len(test) else 0.)
        if benchmark and len(test):
            one = v2.slice_modalities(data['delta'], [test[0]])
            def predict_one():
                gram_one = kernel.transform(one)
                return model.predict(np.c_[gram_one, -gram_one])
            timing = v2.benchmark_head(predict_one)
    else:
        info = dict(fallback='No discordant training pairs; ties retain97')
    return probability, info, discordant, timing


def fit_fold(data, held_out, family, benchmark=False):
    candidates, labels, groups, train, test, supp_train, supp_test = training_candidates(data, held_out)
    kernel = v2.FullKernel().fit(candidates, family)
    model = v2.KernelLogistic().fit(kernel.transform(candidates), labels, groups)
    # The low output is computed independently of high test candidates, even
    # their batch construction. This is the only quality input to acquisition.
    test_low = v2.combine_modalities(v2.slice_modalities(data['low'], test),
                                    v2.slice_modalities(data['supplement'], supp_test))
    q_low = model.predict(kernel.transform(test_low))
    q_high = model.predict(kernel.transform(v2.slice_modalities(high_modalities(data), test)))
    preference, rank_info, discordant, rank_timing = paid_ranker(data, train, test, family, benchmark)
    timing = {}
    if benchmark and len(q_low):
        one = v2.slice_modalities(test_low, [0])
        timing['acquisition'] = v2.benchmark_head(lambda: model.predict(kernel.transform(one)))
    if rank_timing is not None:
        timing['paid_pair_ranking'] = rank_timing
    pair_groups = np.asarray([r['group'] for r in data['rows']])
    info = dict(held_out_group=str(held_out), training_groups=np.unique(groups).tolist(),
        acquisition_training_pair_state_indices=train.tolist(), acquisition_training_supplement_indices=supp_train.tolist(),
        test_pair_state_indices=test.tolist(), test_supplement_indices=supp_test.tolist(),
        acquisition_training_candidates=len(groups), acquisition_training_successes=int(labels.sum()),
        acquisition_training_low_candidates=len(train), acquisition_training_high_candidates=len(train),
        acquisition_training_ordinary_candidates=len(supp_train),
        ranking_training_state_indices=discordant.tolist(), ranking_training_groups=np.unique(pair_groups[discordant]).tolist(),
        acquisition=dict(preprocessing=kernel.info(), fit=model.fit_info,
                         supervision='actual97+actual165+optionalordinary97; no budget identity feature'),
        ranking=rank_info, cpu_single_sample_timing=timing)
    return test, supp_test, q_low[:len(test)], q_low[len(test):], preference, q_high, info


def cross_validate(data, family):
    n, ns = len(data['rows']), len(data['ordinary'])
    q, high, preference, prior = (np.full(n, np.nan) for _ in range(4))
    ordinary, ordinary_prior = np.full(ns, np.nan), np.full(ns, np.nan)
    groups = sorted({r['group'] for r in data['rows'] + data['ordinary']})
    folds = []
    for i, held_out in enumerate(groups):
        test, stest, low_q, ordinary_q, pref, high_q, fold = fit_fold(data, held_out, family, benchmark=i == 0)
        q[test], high[test], preference[test], ordinary[stest] = low_q, high_q, pref, ordinary_q
        prior[test] = ordinary_prior[stest] = fold['acquisition']['fit']['scene_equal_success_prevalence']
        folds.append(fold)
    if not all(np.isfinite(x).all() for x in (q, high, preference, prior, ordinary, ordinary_prior)):
        raise ValueError('Incomplete out-of-fold predictions')
    return dict(low=q, high=high, preference=preference, ordinary=ordinary, prior=prior,
                ordinary_prior=ordinary_prior, folds=folds)


def compare_frozen_ranker(rows, family, preference, mode):
    path = V2_ROOT / ('results_' + mode) / 'PREDICTIONS.json'
    frozen = {r['state_id']: r['paid_pair_preference_offline'] for r in read(path)
              if r['dataset'] == 'paired' and r['family'] == family}
    expected = np.array([frozen[r['state_id']] for r in rows])
    error = float(np.max(np.abs(expected - preference)))
    if not np.allclose(expected, preference, atol=1e-12, rtol=0.):
        raise AssertionError(('Paid ranker changed versus v2', family, mode, error))
    return dict(v2_predictions_sha256=sha(path), max_absolute_difference=error, tolerance=1e-12, unchanged=True)


def analyze(paired_root=v2.PAIRED_ROOT, supplement_root=None, output=None):
    paired_root = Path(paired_root)
    mode = 'augmented' if supplement_root is not None else 'paired_only'
    output = Path(output) if output is not None else ROOT / ('results_' + mode)
    old, data = v2.old_module(paired_root), load_data(paired_root, supplement_root)
    rows, ordinary = data['rows'], data['ordinary']
    low_labels = np.array([r['low_success'] for r in rows], dtype=int)
    high_labels = np.array([r['high_success'] for r in rows], dtype=int)
    results = dict(scope='retrospective development candidate-quality screen; not rollout SR or speed',
        controlled_change='quality acquisition training uses both actual97 and actual165 labels; v2 paid ranker unchanged',
        mode=mode, states=len(rows), paired_scene_groups=len({r['group'] for r in rows}),
        ordinary_candidates=len(ordinary), total_source_candidates=2*len(rows)+len(ordinary),
        ordinary_scene_groups=len({r['group'] for r in ordinary}),
        primary_family=PRIMARY_FAMILY, primary_threshold=PRIMARY_THRESHOLD, thresholds=list(THRESHOLDS), l2=v2.L2,
        source_hashes={'analyze_v3.py':sha(__file__), 'frozen_v2_analyze':sha(V2_ROOT/'analyze_v2.py'),
                       'paired_cases':sha(paired_root/'CASES.json'), 'paired_manifest':sha(paired_root/'MANIFEST.json')},
        models={}, excluded=data['excluded'], supplemental_receipts=data['supplemental_receipts'])
    if supplement_root:
        results['source_hashes'].update(supplement_cases=sha(Path(supplement_root)/'SUPPLEMENT_CASES.json'),
                                       supplement_manifest=sha(Path(supplement_root)/'MANIFEST.json'))
    none = np.zeros(len(rows), dtype=bool)
    oracle = np.array([not r['low_success'] and r['high_success'] for r in rows])
    results['baselines'] = dict(always97=old.summarize_choice(rows, none, none),
        always165_direct=old.summarize_choice(rows, none, ~none, direct=True),
        first10_plans_high_direct=old.summarize_choice(rows, none, np.array([r['index']<10 for r in rows]), direct=True),
        source_label_oracle_with_acquisition_cost=old.summarize_choice(rows, oracle, oracle))
    controls = read(V2_ROOT / ('results_' + mode) / 'RESULTS.json')
    results['source_hashes']['frozen_v2_results'] = sha(V2_ROOT / ('results_' + mode) / 'RESULTS.json')
    results['frozen_v2_controls'] = {f:dict(all=m['subgroups']['all']['thresholds']['0.5'],
        history=m['subgroups']['history_plan']['thresholds']['0.5']) for f,m in controls['models'].items()}
    predictions = []
    for family in FAMILIES:
        started = time.perf_counter()
        cv = cross_validate(data, family)
        q, high_q, preference, qo = cv['low'], cv['high'], cv['preference'], cv['ordinary']
        ranker_identity = compare_frozen_ranker(rows, family, preference, mode)
        subgroups = {}
        for name, subset in (('all',np.ones(len(rows),dtype=bool)),
            ('first_plan',np.array([r['index']==0 for r in rows])),
            ('history_plan',np.array([r['index']>0 for r in rows])),
            ('prefix_all97',np.array([not r.get('prefix_has_high',False) for r in rows]))):
            if not subset.any(): continue
            selected_rows = [r for r,take in zip(rows,subset) if take]
            margin = high_q[subset] - q[subset]
            subgroups[name] = dict(low_quality=old.classification_metrics(low_labels[subset],q[subset]),
                fold_prior_low_quality=old.classification_metrics(low_labels[subset],cv['prior'][subset]),
                candidate_quality=old.classification_metrics(np.c_[low_labels[subset],high_labels[subset]].ravel(),
                    np.c_[q[subset],high_q[subset]].ravel()),
                shared_quality_ranking=old.ranking_metrics(selected_rows,np.c_[q[subset],high_q[subset]]),
                shared_quality_margin=dict(median_absolute=float(np.median(np.abs(margin))),
                    max_absolute=float(np.max(np.abs(margin))), mean_signed=float(margin.mean())),
                paid_pair_ranking=v2.rank_metrics(selected_rows,preference[subset]),
                all_pairs_paid_diagnostic=old.summarize_choice(selected_rows,np.ones(subset.sum(),dtype=bool),preference[subset]>.5+EPS),
                thresholds={str(t):v2.evaluate(selected_rows,q[subset],preference[subset],t,old) for t in THRESHOLDS})
        main, history = subgroups['all']['thresholds']['0.5'], subgroups['history_plan']['thresholds']['0.5']
        gate = bool(main['net_rescue']>0 and history['net_rescue']>0 and main['mean_action_blocks']<165)
        backend = {}
        for source_backend in sorted({r.get('source_backend','unspecified') for r in ordinary}):
            mask=np.array([r.get('source_backend','unspecified')==source_backend for r in ordinary])
            backend[source_backend]=old.classification_metrics([r['low_success'] for r,t in zip(ordinary,mask) if t],qo[mask])
        results['models'][family]=dict(subgroups=subgroups,folds=cv['folds'],paid_ranker_v2_identity=ranker_identity,
            ordinary_low_quality=old.classification_metrics([r['low_success'] for r in ordinary],qo) if ordinary else None,
            ordinary_fold_prior=old.classification_metrics([r['low_success'] for r in ordinary],cv['ordinary_prior']) if ordinary else None,
            ordinary_low_quality_by_source_backend=backend,retrospective_functional_and_block_screen=gate,
            eligible_for_new_rollout=bool(gate and mode=='augmented'),online_ready=False,
            fit_and_oof_wall_s=time.perf_counter()-started)
        acquired, selected=v2.decisions(q,preference)
        for i,row in enumerate(rows):
            predictions.append(dict(dataset='paired',state_id=row['state_id'],group=row['group'],family=family,
                task=row['task'],scene=row['scene'],index=row['index'],low_success=row['low_success'],
                high_success=row['high_success'],delta_sr=row['delta_sr'],low_quality=float(q[i]),
                high_quality_offline=float(high_q[i]),quality_margin_offline=float(high_q[i]-q[i]),
                fold_training_prior=float(cv['prior'][i]),paid_pair_preference_offline=float(preference[i]),
                acquired=bool(acquired[i]),selected_high=bool(selected[i]),
                paid_pair_preference_used=float(preference[i]) if acquired[i] else None,
                hypothetical_action_blocks=232 if acquired[i] else 97))
        for i,row in enumerate(ordinary):
            predictions.append(dict(dataset='ordinary',state_id=row['state_id'],group=row['group'],family=family,
                task=row['task'],scene=row['scene'],index=row['index'],low_success=row['low_success'],
                high_success=None,delta_sr=None,low_quality=float(qo[i]),high_quality_offline=None,
                quality_margin_offline=None,fold_training_prior=float(cv['ordinary_prior'][i]),
                paid_pair_preference_offline=None,acquired=bool(qo[i]<PRIMARY_THRESHOLD),selected_high=None,
                paid_pair_preference_used=None,hypothetical_action_blocks=None))
    results['primary_conclusion']=dict(family=PRIMARY_FAMILY,required_dataset='augmented',threshold=.5,
        can_advance_to_new_rollout=results['models'][PRIMARY_FAMILY]['eligible_for_new_rollout'],
        reason='Same v2 all/history net rescue>0 and saved-state mean blocks<165 screen',
        latency_still_required=True,closed_loop_still_required=True)
    results['rollout_candidate_selection']=v2.choose_rollout_candidate(results['models'],mode)
    write(output/'RESULTS.json',results); write(output/'PREDICTIONS.json',predictions)
    with (output/'PREDICTIONS.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    report=['# 共享97/165候选质量监督：第三轮离线结果','',
        f'模式 {mode}；{len(rows)} 对配对状态，{len(ordinary)} 普通97候选，共 {2*len(rows)+len(ordinary)} 真实来源动作标签。','',
        '只改变质量头训练监督：同时使用训练场景的真实97/165候选及各自结局；线上退出仍只读97。完整特征、L2、LOSO、阈值和独立付费排序保持v2设置。每family已逐状态验证付费排序预测与v2在1e-12内一致。','',
        '|输入|获取165|选165|救回/伤害|后续救回/伤害|平均block|共享quality排序正确率|独立排序正确率|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for family,m in results['models'].items():
        a=m['subgroups']['all'];s=a['thresholds']['0.5'];h=m['subgroups']['history_plan']['thresholds']['0.5']
        report.append(f"|{family}|{s['acquisitions']}|{s['selected_high']}|{s['rescue']}/{s['harm']}|{h['rescue']}/{h['harm']}|{s['mean_action_blocks']:.2f}|{a['shared_quality_ranking']['discordant_pair_accuracy']:.4f}|{a['paid_pair_ranking']['discordant_pair_accuracy']:.4f}|")
    report += ['',f"固定主模型通过：{results['primary_conclusion']['can_advance_to_new_rollout']}；固定探索候选：{results['rollout_candidate_selection']['selected_family']}。",'',
        '这是已多次用于开发的保存状态分析，不是新rollout SR或真实速度。普通候选无匹配165标签，不推断其升级收益。主阈值0.5，0.25/0.75仅描述；不得从测试结果挑阈值。','',
        '共享quality的q165、分差和排序仅为诊断，实际付费后的选择仍使用固定独立ranker。高候选未获取时不参与退出判断。获取双候选累计232 block，所有付费均计入。','',
        '同时报告每折训练先验与Brier/AUC，避免将跨fold先验变化误读为反向信号；没有翻转分数或事后校准。完整对照和CPU头计时见RESULTS.json。']
    (output/'REPORT_ZH.md').write_text('\n'.join(report)+'\n')
    print('QUALITY_V3_ANALYSIS_COMPLETE',mode,len(rows),len(ordinary),str(output),flush=True)
    return results


def verify_manifest():
    path=ROOT/'MANIFEST.json'
    files=read(path)['files']
    for required in (Path(__file__).resolve(),V2_ROOT/'analyze_v2.py'):
        if str(required) not in files: raise ValueError(('Analysis code not sealed',str(required)))
    for source,digest in files.items():
        if sha(source)!=digest:raise ValueError(('Sealed dependency changed',source))
    print('V3_MANIFEST_VERIFIED',len(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--paired-root',type=Path,default=v2.PAIRED_ROOT)
    parser.add_argument('--supplement-root',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();verify_manifest();analyze(args.paired_root,args.supplement_root,args.output)
