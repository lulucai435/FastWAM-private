"""Scene-held-out quality scoring of actual, outcome-labelled candidates.

This module never substitutes an eager replay action for a labelled source
action. All data-dependent transformations are learned inside each training
fold. Precomputed high-candidate scores are consulted only after acquisition.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
FAMILIES = ('phase_action', 'prefix_action', 'world_action')
VARIANTS = ('quality_bce', 'quality_bce_pairwise')
THRESHOLDS = (.25, .5, .75)
L2 = .1
EPS = 1e-12


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class Reducer:
    """Training-only zscore and rank-limited PCA via a small row Gram matrix."""
    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError('PCA training data must be finite and two-dimensional')
        self.mean = x.mean(0); self.std = x.std(0)
        self.active = self.std > EPS
        z = (x[:, self.active] - self.mean[self.active]) / self.std[self.active]
        if z.shape[1] == 0:
            self.axes = np.empty((0, 0)); self.eigenvalues = np.empty(0)
        else:
            gram = z @ z.T
            eigenvalues, vectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1]
            cutoff = max(EPS, float(eigenvalues.max()) * 1e-10)
            order = order[eigenvalues[order] > cutoff][:min(3, len(x)-1)]
            self.eigenvalues = eigenvalues[order]
            self.axes = (vectors[:, order].T @ z) / np.sqrt(self.eigenvalues)[:, None]
        reduced = z @ self.axes.T
        self.coordinate_scale = np.maximum(reduced.std(0), EPS)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('PCA test shape or finiteness mismatch')
        z = (x[:, self.active] - self.mean[self.active]) / self.std[self.active]
        return (z @ self.axes.T) / self.coordinate_scale

    def info(self):
        return dict(input_dimensions=len(self.mean), active_dimensions=int(self.active.sum()),
                    output_dimensions=len(self.axes), fit_scope='training candidate rows only',
                    training_mean_sha256=hashlib.sha256(self.mean.tobytes()).hexdigest())


def modalities_for(family):
    if family not in FAMILIES: raise ValueError(family)
    return ('state', 'action') + (() if family == 'phase_action' else ('prefix',)) + (
        ('world',) if family == 'world_action' else ())


def build_design(modalities, family, train, test):
    """Fit a separate train-only reducer for each included modality."""
    train_z, test_z, reducers = {}, {}, {}
    for name in modalities_for(family):
        reducer = Reducer().fit(modalities[name][train])
        train_z[name] = reducer.transform(modalities[name][train])
        test_z[name] = reducer.transform(modalities[name][test])
        reducers[name] = reducer.info()

    def expand(z):
        pieces = [z[name] for name in modalities_for(family)]
        # Candidate-dependent interactions let the same state prefer different
        # candidate actions; an additive state intercept would cancel in ranking.
        for name in modalities_for(family):
            if name != 'action':
                pieces.append((z[name][:, :, None] * z['action'][:, None, :]).reshape(len(z[name]), -1))
        return np.concatenate(pieces, axis=1)

    a, b = expand(train_z), expand(test_z)
    mean, std = a.mean(0), a.std(0); active = std > EPS
    a = (a[:, active] - mean[active]) / std[active]
    b = (b[:, active] - mean[active]) / std[active]
    return a, b, dict(modalities=reducers, design_dimensions=int(active.sum()),
                      final_scaling_fit_scope='training candidates only')


def scene_weights(groups):
    groups = np.asarray(groups)
    weights = np.array([1. / np.count_nonzero(groups == group) for group in groups])
    return weights / weights.sum()


def fit_predict(train, test, labels, groups, variant='quality_bce'):
    labels = np.asarray(labels, dtype=float); groups = np.asarray(groups)
    if variant not in VARIANTS: raise ValueError(variant)
    weights = scene_weights(groups)
    if np.unique(labels).size == 1:
        scene_mean = [labels[groups == group].mean() for group in np.unique(groups)]
        prior = (sum(scene_mean) + .5) / (len(scene_mean) + 1)
        return np.full(len(test), prior), dict(fallback='single training class', probability=float(prior))
    x = np.column_stack((np.ones(len(train)), train))
    z = np.column_stack((np.ones(len(test)), test))
    if len(labels) % 2 or np.any(groups[::2] != groups[1::2]):
        raise ValueError('Training candidate pairs must remain adjacent')
    discordant = labels[::2] != labels[1::2]
    pair_x = x[1::2][discordant] - x[::2][discordant]
    pair_y = labels[1::2][discordant]
    pair_weights = (weights[::2]+weights[1::2])[discordant]
    if pair_weights.size: pair_weights = pair_weights/pair_weights.sum()

    def objective(beta):
        eta = x @ beta
        loss = weights @ (np.logaddexp(0., eta) - labels*eta) + .5*L2*(beta[1:] @ beta[1:])
        gradient = x.T @ (weights*(expit(eta)-labels))
        gradient[1:] += L2*beta[1:]
        if variant == 'quality_bce_pairwise' and pair_weights.size:
            pair_eta = pair_x @ beta
            loss += pair_weights @ (np.logaddexp(0., pair_eta)-pair_y*pair_eta)
            gradient += pair_x.T @ (pair_weights*(expit(pair_eta)-pair_y))
        return float(loss), gradient

    initial = np.zeros(x.shape[1]); prior = np.clip(weights @ labels, 1e-6, 1-1e-6)
    initial[0] = np.log(prior/(1-prior))
    result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                      options=dict(maxiter=500, ftol=1e-12, gtol=1e-8, maxls=50))
    gradient_inf = float(np.max(np.abs(objective(result.x)[1])))
    if not result.success and gradient_inf > 1e-5:
        raise RuntimeError(('Logistic fit failed', result.message, gradient_inf))
    return expit(z @ result.x), dict(success=bool(result.success), iterations=int(result.nit),
        gradient_inf=gradient_inf, coefficients=result.x.tolist(), l2=L2,
        weighted_success_prevalence=float(weights @ labels), class_balanced=False)


def cross_validate(rows, modalities, family, variant='quality_bce'):
    groups = np.repeat([row['group'] for row in rows], 2)
    labels = np.array([[row['low_success'], row['high_success']] for row in rows], dtype=int).ravel()
    if len(np.unique(groups)) < 2: raise ValueError('At least two independent scene groups required')
    predictions = np.full(len(labels), np.nan); folds = []
    for held_out in np.unique(groups):
        train = np.flatnonzero(groups != held_out); test = np.flatnonzero(groups == held_out)
        assert set(train//2).isdisjoint(set(test//2))
        assert set(groups[train]).isdisjoint(set(groups[test]))
        a, b, preprocessing = build_design(modalities, family, train, test)
        predictions[test], fit = fit_predict(a, b, labels[train], groups[train], variant)
        folds.append(dict(held_out_group=str(held_out), training_groups=np.unique(groups[train]).tolist(),
                          train_state_indices=np.unique(train//2).tolist(),
                          test_state_indices=np.unique(test//2).tolist(),
                          training_candidates=len(train), training_successes=int(labels[train].sum()),
                          preprocessing=preprocessing, fit=fit))
    assert np.isfinite(predictions).all()
    return predictions.reshape(-1, 2), folds


def classification_metrics(labels, scores):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    positive, negative = scores[labels == 1], scores[labels == 0]
    auc = float(np.mean((positive[:, None] > negative) + .5*(positive[:, None] == negative))) if len(positive) and len(negative) else None
    clipped = np.clip(scores, 1e-12, 1-1e-12)
    return dict(candidates=len(labels), success_prevalence=float(labels.mean()), auc=auc,
                brier=float(np.mean((scores-labels)**2)),
                log_loss=float(-np.mean(labels*np.log(clipped)+(1-labels)*np.log1p(-clipped))))


def ranking_metrics(rows, score):
    delta = np.array([row['delta_sr'] for row in rows]); margin = score[:, 1]-score[:, 0]
    result = {}
    for name, selected, wanted in [('rescue', delta == 1, 1), ('harm', delta == -1, -1)]:
        values = margin[selected]
        result[name] = dict(pairs=len(values), correct=int((values*wanted > EPS).sum()),
            ties=int((np.abs(values) <= EPS).sum()),
            accuracy=float(np.mean(values*wanted > EPS)) if len(values) else None,
            mean_high_minus_low_score=float(values.mean()) if len(values) else None)
    selected = delta != 0
    result['discordant_pair_accuracy'] = float(np.mean(margin[selected]*delta[selected] > EPS)) if selected.any() else None
    return result


def decisions(low_score, high_score, threshold):
    low_score, high_score = np.asarray(low_score), np.asarray(high_score)
    if low_score.shape != high_score.shape: raise ValueError('Candidate scores must be paired')
    acquired = low_score < threshold
    selected_high = np.zeros(low_score.shape, dtype=bool)
    # Crucially, the branch decision never consults a high-candidate feature.
    selected_high[acquired] = high_score[acquired] > low_score[acquired] + EPS
    return acquired, selected_high


def summarize_choice(rows, acquired, selected_high, direct=False):
    low = np.array([row['low_success'] for row in rows], dtype=int)
    high = np.array([row['high_success'] for row in rows], dtype=int)
    acquired, selected_high = np.asarray(acquired, dtype=bool), np.asarray(selected_high, dtype=bool)
    if not direct and np.any(selected_high & ~acquired): raise ValueError('Cannot select an unacquired candidate')
    selected = np.where(selected_high, high, low)
    calls = np.where(selected_high, 165, 97) if direct else 97 + 135*acquired.astype(int)
    weights = scene_weights([row['group'] for row in rows])
    return dict(states=len(rows), scene_groups=len({row['group'] for row in rows}),
        acquisitions=int(acquired.sum()), selected_high=int(selected_high.sum()),
        rescue=int(((low == 0) & (selected == 1)).sum()),
        harm=int(((low == 1) & (selected == 0)).sum()),
        net_rescue=int((selected-low).sum()), observed_source_candidate_successes=int(selected.sum()),
        saved_state_success_fraction=float(selected.mean()), scene_equal_success_fraction=float(weights @ selected),
        low_successes=int(low.sum()), high_successes=int(high.sum()),
        mean_action_blocks=float(calls.mean()), total_action_blocks=int(calls.sum()),
        direct_budget_selection=bool(direct), physical_latency_claim=False)


def random_expected(rows, acquisitions, prefer_high=None):
    """Exact expectation of a uniform size-K subset of these saved states."""
    n = len(rows); probability = acquisitions/n
    low = np.array([row['low_success'] for row in rows], dtype=int)
    high = np.array([row['high_success'] for row in rows], dtype=int)
    eligible = np.ones(n, dtype=bool) if prefer_high is None else np.asarray(prefer_high, dtype=bool)
    delta = (high-low)*eligible
    return dict(states=n, acquisitions=acquisitions, expected_selected_high=float(probability*eligible.sum()),
        expected_rescue=float(probability*(delta == 1).sum()), expected_harm=float(probability*(delta == -1).sum()),
        expected_net_rescue=float(probability*delta.sum()),
        expected_observed_source_candidate_successes=float(low.sum()+probability*delta.sum()),
        mean_action_blocks=float(97+135*probability),
        interpretation='Exact saved-state expectation at matched acquisition count; not a causal closed-loop random rollout')


def evaluate(rows, score, threshold):
    acquired, selected_high = decisions(score[:, 0], score[:, 1], threshold)
    result = summarize_choice(rows, acquired, selected_high)
    result.update(threshold=threshold, acquire_operator='<', select_high_operator='> low+1e-12',
                  random_force_high_expected=random_expected(rows, int(acquired.sum())),
                  random_acquire_same_ranker_expected=random_expected(rows, int(acquired.sum()), score[:, 1] > score[:, 0]+EPS))
    return result


def candidate_arrays(features):
    """The explicit source name wins; fallback action name is source by schema."""
    values = []
    for budget in (97, 165):
        key = f'source_action{budget}' if f'source_action{budget}' in features else f'action{budget}'
        action = np.asarray(features[key], dtype=np.float64)
        if action.shape == (1, 32, 14): action = action[0]
        if action.shape != (32, 14) or not np.isfinite(action).all(): raise ValueError((key, action.shape))
        values.append(action[:8].reshape(-1))
    return np.stack(values)


def make_modalities(rows, features):
    result = {key: [] for key in ('state', 'action', 'prefix', 'world')}
    for row, arrays in zip(rows, features):
        previous = row.get('previous_budget')
        state = np.r_[np.log1p(row['index']), row['index'] > 0, previous is not None,
                      0 if previous is None else previous/165., np.asarray(arrays['proprio']).ravel()]
        result['state'].append(np.repeat(state[None], 2, axis=0))
        result['action'].append(candidate_arrays(arrays))
        for key, source in [('prefix', 'prefix_hidden'), ('world', 'world')]:
            value = np.asarray(arrays[source], dtype=np.float64).ravel()
            result[key].append(np.repeat(value[None], 2, axis=0))
    result = {key: np.concatenate(value) for key, value in result.items()}
    if any(not np.isfinite(value).all() for value in result.values()): raise ValueError('Nonfinite feature')
    return result


def load_dataset(root):
    manifest = read(root/'CASES.json'); raw_rows = manifest.get('rows', manifest.get('cases'))
    if not isinstance(raw_rows, list): raise ValueError('CASES must contain rows')
    cases_hash, manifest_hash = sha(root/'CASES.json'), sha(root/'MANIFEST.json')
    rows, features, receipts, excluded = [], [], [], []
    for row in raw_rows:
        if not row.get('primary_eligible', True):
            excluded.append(dict(state_id=row['state_id'], reason='not primary eligible')); continue
        if type(row.get('low_success')) is not bool or type(row.get('high_success')) is not bool:
            raise ValueError(('Both candidate success labels required', row['state_id']))
        if int(row['high_success'])-int(row['low_success']) != row['delta_sr']:
            raise ValueError('Paired outcome difference mismatch')
        folder = root/'features'/row['state_id']; complete = read(folder/'COMPLETE.json')
        if complete['state_id'] != row['state_id'] or complete['cases_sha256'] != cases_hash:
            raise ValueError('Wrong state or case manifest binding')
        if complete['manifest_sha256'] != manifest_hash or complete['input_sha256'] != row['current']['sha256']:
            raise ValueError('Wrong execution manifest or source input binding')
        expected = complete.get('features_sha256', complete.get('npz_sha256'))
        if expected is None or sha(folder/'FEATURES.npz') != expected:
            raise ValueError(('FEATURES digest mismatch', row['state_id']))
        metadata_path = folder/'METADATA.json'
        if 'metadata_sha256' in complete and sha(metadata_path) != complete['metadata_sha256']:
            raise ValueError('METADATA digest mismatch')
        with np.load(folder/'FEATURES.npz', allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        for budget, label in [(97,'low'),(165,'high')]:
            key = f'source_action{budget}' if f'source_action{budget}' in arrays else f'action{budget}'
            source = np.ascontiguousarray(arrays[key], dtype=np.float32)
            if hashlib.sha256(source.tobytes()).hexdigest() != row[label]['action_sha256']:
                raise ValueError(('Candidate action does not match outcome source', row['state_id'], budget))
        rows.append(row); features.append(arrays); receipts.append(complete)
    if not rows: raise ValueError('No eligible states')
    return rows, make_modalities(rows, features), receipts, excluded


def analyze(root=ROOT):
    root = Path(root); rows, modalities, receipts, excluded = load_dataset(root)
    low = np.array([row['low_success'] for row in rows]); high = np.array([row['high_success'] for row in rows])
    labels = np.stack((low, high), axis=1)
    results = dict(scope='retrospective saved-state candidate-quality screening; not rollout SR',
        states=len(rows), scene_groups=len({row['group'] for row in rows}), excluded=excluded,
        source_hashes={name:sha(root/name) for name in ('CASES.json', 'ANALYSIS_PROTOCOL.json', 'analyze.py')},
        label_counts=dict(rescue=int((~low & high).sum()), harm=int((low & ~high).sum()),
                          both_success=int((low & high).sum()), both_failure=int((~low & ~high).sum())),
        baselines={}, models={}, collection_receipts=receipts)
    none = np.zeros(len(rows), dtype=bool); all_rows = ~none
    phase = np.array([row['index'] < 10 for row in rows])
    results['baselines'] = dict(always97=summarize_choice(rows, none, none),
        always165_direct=summarize_choice(rows, none, all_rows, direct=True),
        first10_plans_high_direct=summarize_choice(rows, none, phase, direct=True),
        source_label_oracle_with_acquisition_cost=summarize_choice(rows, ~low & high, ~low & high))
    prediction_rows = []
    for family, variant in [(f,v) for f in FAMILIES for v in VARIANTS]:
        name = family + '/' + variant
        started = time.perf_counter(); score, folds = cross_validate(rows, modalities, family, variant)
        groups = {}
        for name, subset in [('all', np.ones(len(rows), dtype=bool)),
                             ('first_plan', np.array([r['index'] == 0 for r in rows])),
                             ('history_plan', np.array([r['index'] > 0 for r in rows])),
                             ('prefix_all97', np.array([not r.get('prefix_has_high',False) for r in rows])),
                             ('prefix_has_high', np.array([r.get('prefix_has_high',False) for r in rows]))]:
            if not subset.any(): continue
            selected_rows = [row for row, chosen in zip(rows, subset) if chosen]
            groups[name] = dict(candidate_metrics=classification_metrics(labels[subset].ravel(), score[subset].ravel()),
                               ranking=ranking_metrics(selected_rows, score[subset]),
                               thresholds={str(t):evaluate(selected_rows, score[subset], t) for t in THRESHOLDS})
        acquisition, chosen = decisions(score[:, 0], score[:, 1], .5)
        main = groups['all']['thresholds']['0.5']
        historical_net = groups.get('history_plan',{}).get('thresholds',{}).get('0.5',{}).get('net_rescue',0)
        results['models'][family + '/' + variant] = dict(family=family, variant=variant, subgroups=groups, folds=folds,
            first10_acquire_same_ranker=summarize_choice(rows, phase, phase & (score[:, 1] > score[:, 0]+EPS)),
            retrospective_functional_screen=bool(main['net_rescue']>0 and historical_net>0),
            selected_state_compute_below165=bool(main['mean_action_blocks']<165),
            online_ready=False, online_ready_reason='Retrospective screening only; actual gate latency and new closed-loop validation required',
            fit_and_oof_wall_s=time.perf_counter()-started)
        for i, row in enumerate(rows):
            prediction_rows.append(dict(state_id=row['state_id'], group=row['group'], family=family, variant=variant,
                task=row['task'], scene=row['scene'], index=row['index'],
                low_success=row['low_success'], high_success=row['high_success'], delta_sr=row['delta_sr'],
                low_score=float(score[i, 0]), high_score_offline=float(score[i, 1]),
                acquired=bool(acquisition[i]), selected_high=bool(chosen[i]),
                high_score_used_online=float(score[i, 1]) if acquisition[i] else None,
                selected_success=bool(high[i] if chosen[i] else low[i]),
                hypothetical_action_blocks=232 if acquisition[i] else 97))
    out=root/'results'; write(out/'RESULTS.json', results); write(out/'PREDICTIONS.json', prediction_rows)
    with (out/'PREDICTIONS.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(prediction_rows[0])); writer.writeheader(); writer.writerows(prediction_rows)
    report = ['# 候选动作质量评分：离线开发状态筛查', '',
        f"共 {len(rows)} 个成对状态、{results['scene_groups']} 个场景组；救回/伤害/都成功/都失败 = "
        + '/'.join(str(results['label_counts'][key]) for key in ('rescue','harm','both_success','both_failure')) + '。', '',
        '标签对应真实源候选动作。eager重放输出和terminal hidden不能借用编译源动作的成功标签；本次模型仅使用真实source动作、当前state/world编码与共享前缀hidden。', '',
        '所有候选来自已被多轮探索使用的旧开发数据。以下数字是所保存状态上、固定后续策略下的候选结局，**不是完整rollout的SR，也不是独立新场景验证**。', '',
        '场景留一交叉验证；每折的标准化、PCA和逻辑回归只使用训练场景。主阈值固定0.5；低分才获取高候选，支付232 block后，仅当高候选分更高才替换。', '',
        '|方法/主阈值|获取165候选|最终选165|救回|伤害|净救回|候选成功数|平均block|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, summary in results['baselines'].items():
        report.append(f"|{name}|{summary['acquisitions']}|{summary['selected_high']}|{summary['rescue']}|{summary['harm']}|{summary['net_rescue']}|{summary['observed_source_candidate_successes']}/{len(rows)}|{summary['mean_action_blocks']:.2f}|")
    for name, model in results['models'].items():
        summary=model['subgroups']['all']['thresholds']['0.5']
        report.append(f"|{name}|{summary['acquisitions']}|{summary['selected_high']}|{summary['rescue']}|{summary['harm']}|{summary['net_rescue']}|{summary['observed_source_candidate_successes']}/{len(rows)}|{summary['mean_action_blocks']:.2f}|")
    report += ['', '相同获取次数的随机对照为均匀抽样的精确离线期望，详见RESULTS.json；它不代表闭环轨迹中相同的实际预算。0.25/0.75阈值和首plan/历史plan分层全部保留，不按结果挑阈值。', '',
        '本发现集富集了失败和干预状态，不能用其获取高候选比例或平均block推断完整rollout的速度，也不能把模型分数当已校准的部署成功概率。功能筛查与真实分布上的效率验证应分别判断。', '',
        'world_action比其他模型包含更多交互维度，即使改善，也不能单凭此表归因于世界信息的独立价值。模型读出/PCA/评分/数据传输的在线延迟尚未由该CPU分析测量，block数不能代替加速。', '',
        '源动作来自编译策略，而部分state表示由eager重放编码；未来部署必须固定后端并重新验证候选分布与闭环行为。候选在固定97后续策略下的结局不能直接推出多次使用此评分器后的整轨迹结局。']
    (out/'REPORT_ZH.md').write_text('\n'.join(report)+'\n')
    print('QUALITY_ANALYSIS_COMPLETE',len(rows),results['scene_groups'],str(out),flush=True)
    return results


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT)
    analyze(parser.parse_args().root)
