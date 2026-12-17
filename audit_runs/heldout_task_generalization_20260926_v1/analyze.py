"""Fixed l19/V/relative-L2 analysis. No candidate search or fitted classifier."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from common import HERE, SEEDS, module, read, relative_l2, save, sha


def statistics_modules():
    return (module('locked_statistics', HERE / 'statistics_reference.py'),
            module('independent_statistics', HERE / 'statistics_independent.py'))


def describe(score, k4, full, tasks):
    reference, independent = statistics_modules()
    if len(score):
        result = reference.describe(score, k4, full, tasks)
        for key, value in independent.metrics(score, k4, full, tasks).items():
            independent.close(value, result[key])
        return result
    return dict(n=0, reliable=0, stale=0, reliable_fraction=None,
        rho_k4=None, rho_full16=None, task_demeaned_rho_k4=None,
        task_demeaned_rho_full16=None, reliable_auroc=None, reliable_ap=None,
        stale_auroc=None, stale_ap=None, classification_undefined_reason='no_transitions',
        rho_undefined_reason='no_transitions')


def distribution(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    counts = dict(positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values),
                  zero=sum(x == 0 for x in values), undefined=len(rows) - len(values))
    q = np.quantile(values, [.25, .5, .75]).tolist() if values else [None] * 3
    return dict(**counts, positive_fraction_all=counts['positive'] / len(rows) if rows else None,
        positive_fraction_defined=counts['positive'] / len(values) if values else None,
        q1=q[0], median=q[1], q3=q[2], quartile_method='numpy linear; defined tasks only')


def summarize(cat, scores, cohort):
    tr = cat['transitions']
    assert scores.shape == (len(tr), 4) and np.isfinite(scores).all()
    signal = scores.mean(axis=1)
    k4 = np.array([r['k4_rmse'] for r in tr])
    full = np.array([r['full16_rmse'] for r in tr])
    assert np.isfinite(k4).all() and np.isfinite(full).all()
    assert all(bool(r['reliable']) == (r['k4_rmse'] < .1) for r in tr)
    task_ids = np.array([f"{r['key'][0]}/task{r['key'][1]}" for r in tr], dtype=str)
    per_task = []
    for task in cohort['tasks']:
        name = f"{task['suite']}/task{task['task']}"
        mask = task_ids == name
        episodes = [e for e in cat['episodes'] if e['key'][:2] == [task['suite'], task['task']]]
        per_task.append(dict(task=name, description=task['name'], episodes=len(episodes),
            successes=sum(e['success'] for e in episodes),
            **describe(signal[mask], k4[mask], full[mask], task_ids[mask])))
    assert set(task_ids).issubset({r['task'] for r in per_task})
    return dict(tasks=len(per_task), episodes=len(cat['episodes']),
        successes=sum(e['success'] for e in cat['episodes']), transitions=len(tr),
        pooled=describe(signal, k4, full, task_ids), per_task=per_task,
        task_k4_distribution=distribution(per_task, 'rho_k4'),
        task_full16_distribution=distribution(per_task, 'rho_full16'))


def collect_scores(root, cat, complete):
    """Verify all state bundles, pairing, original labels, and two distance reductions."""
    states = cat['states']
    assert cat['seeds'] == list(SEEDS)
    assert [r['id'] for r in complete['states']] == list(range(len(states)))
    assert [s['id'] for s in states] == list(range(len(states)))
    assert sha(root / 'INPUTS.json') == complete['inputs_sha256']
    assert sha(root / 'features/runtime.json') == complete['runtime_sha256']
    expected_calls = sum(4 if s['has_next'] else 1 for s in states)
    assert complete['counts'] == dict(warmup_calls=3, measured_calls=expected_calls,
                                    completed_action_nfe=10 * (expected_calls + 3))
    within_seed_differences = 0
    for state, row in zip(states, complete['states']):
        assert row['key'] == state['key'] and row['source_sha256'] == state['sha256']
        assert Path(row['file']).name == row['file']
        assert sha(root / 'features' / row['file']) == row['sha256']
        assert sha(state['file']) == state['sha256']
        seeds = list(SEEDS) if state['has_next'] else [71]
        assert [c['seed'] for c in row['calls']] == seeds
        for call in row['calls']:
            assert call['trace']['prefill'] == [dict(tokens=294, current_tokens=98,
                current_cannot_see_future=True, future_can_see_all=True)]
            actions = call['trace']['action']
            assert len(actions) == 10 and all(a['mask_shape'] == [32, 130] and
                a['key_shapes'] == [[1, 98, 3072]] * 30 and
                a['value_shapes'] == [[1, 98, 3072]] * 30 for a in actions)
            assert all(call[k] for k in ('global_rng_unchanged', 'sampling_equal_collection', 'latent_equal_collection'))
            within_seed_differences += not call['current_l19_V_equal_seed71']

    def bundle(state_id):
        state, row = states[state_id], complete['states'][state_id]
        x = torch.load(root / 'features' / row['file'], map_location='cpu', weights_only=True)
        assert x['key'] == state['key'] and x['layer'] == 19 and x['feature'] == 'V'
        assert x['current_seed'] == 71 and x['future_seeds'] == (list(SEEDS) if state['has_next'] else [])
        for name, shape in [('current', (98, 3072)), ('future', (4 if state['has_next'] else 0, 98, 3072))]:
            assert x[name].shape == shape and x[name].dtype == torch.bfloat16 and torch.isfinite(x[name]).all()
        return x

    # Also validate terminal-only bundles, even if an episode contributes no pair.
    for s in states:
        bundle(s['id'])
    scores = np.empty((len(cat['transitions']), 4), dtype=np.float64)
    seen = set()
    for i, tr in enumerate(cat['transitions']):
        p, c = [states[tr[k]] for k in ('previous_state', 'current_state')]
        assert tuple(tr['key']) not in seen
        seen.add(tuple(tr['key']))
        assert p['has_next'] and c['has_previous'] and c['key'] == tr['key']
        assert p['key'][:3] == c['key'][:3] and p['key'][3] + 1 == c['key'][3]
        assert c['env_step'] - p['env_step'] == 16
        with np.load(p['file'], allow_pickle=False) as a, np.load(c['file'], allow_pickle=False) as b:
            delta = a['normalized_action'][16:32] - b['normalized_action'][:16]
            assert delta.shape == (16, 7) and delta.dtype == np.float32
            assert float(np.sqrt(np.mean(delta[:4] ** 2))) == tr['k4_rmse']
            assert float(np.sqrt(np.mean(delta ** 2))) == tr['full16_rmse']
        future, current = bundle(p['id'])['future'].float().numpy(), bundle(c['id'])['current'].float().numpy()
        for j in range(4):
            scores[i, j] = relative_l2(future[j], current)
            delta = future[j].astype(np.float64) - current.astype(np.float64)
            alt = np.sqrt(np.sum(delta ** 2)) / max(np.sqrt(np.sum(current.astype(np.float64) ** 2)), 1e-12)
            np.testing.assert_allclose(scores[i, j], alt, rtol=2e-10, atol=2e-12)
        if i % 50 == 0:
            print('HELDOUT_FIXED_SCORE_VERIFIED', i, flush=True)
    assert seen == {tuple(s['key']) for s in states if s['has_previous']}
    return scores, within_seed_differences


def render(result):
    def n(x):
        return 'NA' if x is None else f'{x:.6f}'
    held, dev = result['heldout'], result['development']
    lines = ['# Held-out task generalization audit', '',
        'Task-general signal: PENDING SCIENTIFIC REVIEW (not a verdict).', '',
        'Fixed zero-based l19 / V / relative L2; positive distance means larger tail error. '
        'H32 / N10 / E16, unchanged checkpoint and preprocessing. Mean of four scalar distances '
        '(future-noise seeds71–74), current seed71. No reselection, sign flip, threshold tuning or classifier.', '',
        f"Held out from feature selection: 28 tasks (task3–9 per suite), 84 episodes, {held['transitions']} transitions; "
        f"{held['successes']} successful episodes. All failed episodes are retained. Initial states0/1/2 per task.", '',
        f"Reliable / stale transitions: {held['pooled']['reliable']} / {held['pooled']['stale']}; "
        'AUROC/AP are undefined when only one class is present.', '',
        '## Development comparison', '',
        '| Metric | Development: 12 tasks | Held-out: 28 tasks |', '|---|---:|---:|']
    for key in ('rho_k4', 'task_demeaned_rho_k4', 'rho_full16', 'task_demeaned_rho_full16',
                'reliable_auroc', 'reliable_ap', 'stale_ap', 'reliable_fraction'):
        lines.append(f"| {key} | {n(dev['pooled'][key])} | {n(held['pooled'][key])} |")
    for label, field in [('K4', 'task_k4_distribution'), ('Full16', 'task_full16_distribution')]:
        lines += ['', f'## {label} task-level distribution', '',
            '| Cohort | Positive / negative / zero / undefined | Positive / all | Positive / defined | Q1 | Median | Q3 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name, data in [('Development', dev), ('Held-out', held)]:
            d = data[field]
            lines.append(f"| {name} | {d['positive']} / {d['negative']} / {d['zero']} / {d['undefined']} | "
                f"{n(d['positive_fraction_all'])} | {n(d['positive_fraction_defined'])} | "
                f"{n(d['q1'])} | {n(d['median'])} | {n(d['q3'])} |")
    lines += ['', '## All held-out tasks', '',
        '| Task | Description | Episodes | Successes | Transitions | K4 rho | Full16 rho |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in held['per_task']:
        lines.append(f"| {r['task']} | {r['description']} | {r['episodes']} | {r['successes']} | "
                     f"{r['n']} | {n(r['rho_k4'])} | {n(r['rho_full16'])} |")
    lines += ['', 'K4 = normalized-action RMSE(old[16:20], new[:4]); full16 uses old[16:32], new[:16]. '
        'Reliable remains strictly K4 < 0.1. Labels use original executed-policy plans, not replay actions. '
        'Task demeaning subtracts raw within-task means before ranking. Undefined correlations are retained; '
        'quartiles use defined tasks only, with linear interpolation.', '',
        'These tasks are held out from signal selection, not necessarily policy training. '
        'Three episodes per task and dependent within-episode transitions limit precision. '
        'No population confidence interval, causality or online availability at t is claimed: '
        'the signal requires the realized current(t+16).', '',
        'This automatically generated draft requires post-run artifact review and a descriptive PASS/PARTIAL/FAIL verdict.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    root = parser.parse_args().output
    cat, cohort = read(root / 'INPUTS.json'), read(HERE / 'COHORT.json')
    assert cat['cohort_sha256'] == sha(HERE / 'COHORT.json')
    expected = {(r['suite'], r['task'], e) for r in cohort['tasks'] for e in range(3)}
    assert len(cat['episodes']) == 84 and {tuple(e['key']) for e in cat['episodes']} == expected
    complete = read(root / 'features/FEATURES_COMPLETE.json')
    torch.set_num_threads(2)
    scores, differences = collect_scores(root, cat, complete)
    held = summarize(cat, scores, cohort)
    dev_a = read(HERE / 'DEVELOPMENT_SUMMARY.json')['A']
    dev = dict(tasks=12, episodes=36, successes=33, transitions=372, pooled=dev_a,
        task_k4_distribution=distribution(list(dev_a['per_task'].values()), 'rho_k4'),
        task_full16_distribution=distribution(list(dev_a['per_task'].values()), 'rho_full16'))
    result = dict(signal=cohort['signal'], heldout=held, development=dev,
        within_seed_current_differences=differences, scientific_review_complete=False,
        inputs_sha256=sha(root / 'INPUTS.json'),
        features_complete_sha256=sha(root / 'features/FEATURES_COMPLETE.json'))
    np.savez_compressed(root / 'fixed_scores.npz', scores=scores,
        transition_keys=np.array([str(t['key']) for t in cat['transitions']], dtype=str))
    save(root / 'SUMMARY.json', result)
    with (root / 'per_task.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(held['per_task'][0]))
        writer.writeheader()
        writer.writerows(held['per_task'])
    (root / 'RESULTS_DRAFT.md').write_text(render(result))
    save(root / 'ANALYSIS_COMPLETE.json', dict(fixed_candidates=1, tasks=28, episodes=84,
        independent_statistics_checked=True, original_labels_checked=True,
        artifacts={name: sha(root / name) for name in
            ('fixed_scores.npz', 'SUMMARY.json', 'per_task.csv', 'RESULTS_DRAFT.md')}))
    print('HELDOUT_ANALYSIS_COMPLETE', held['transitions'], flush=True)


if __name__ == '__main__':
    main()
