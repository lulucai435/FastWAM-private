"""Publish the reviewed fixed-signal specificity audit, preserving prior results."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'frozen_v1'))
from common import PREVIOUS, catalog, module, read, save, sha

FIELDS = ('rho_k4', 'task_demeaned_rho_k4', 'rho_full16', 'task_demeaned_rho_full16',
          'reliable_auroc', 'reliable_ap', 'stale_auroc', 'stale_ap')


def main():
    r = read(HERE / 'FULL_SUMMARY.json')
    cpu = HERE.parent / 'future_kv_specificity_20260925_v1/cpu_v1'
    partial = read(cpu / 'PARTIAL_SUMMARY.json')
    verified = read(cpu / 'CPU_VERIFIED.json')
    assert sha(cpu / 'PARTIAL_SUMMARY.json') == verified['summary_sha256']
    assert r['A'] == partial['A'] and r['C'] == partial['C']
    assert sha(HERE / 'complete_B.npz') == r['complete_B_sha256']
    assert sha(cpu / 'fixed_scores.npz') == r['cpu_scores_sha256'] == verified['score_file_sha256']
    cat = catalog()
    tr = cat['transitions']
    with np.load(HERE / 'complete_B.npz', allow_pickle=False) as d:
        b, supplemented = d['B'].copy(), d['supplemented'].copy()
        assert d['transition_keys'].tolist() == [str(t['key']) for t in tr]
    with np.load(cpu / 'fixed_scores.npz', allow_pickle=False) as d:
        a, c, old_b, donors = d['A'].copy(), d['C'].copy(), d['B_partial'].copy(), d['donors'].copy()
        assert d['transition_keys'].tolist() == [str(t['key']) for t in tr]
        assert d['assignment_seeds'].tolist() == list(range(1000, 1064))
    assert b.shape == a.shape == (372,) and c.shape == donors.shape == (64, 372)
    assert np.isfinite(b).all() and supplemented.sum() == 36
    assert np.array_equal(supplemented, ~np.isfinite(old_b))
    assert np.array_equal(b[~supplemented], old_b[~supplemented])
    tasks = np.array([f"{t['key'][0]}/task{t['key'][1]}" for t in tr])
    episodes = np.array([t['key'][2] for t in tr])
    k4 = np.array([t['k4_rmse'] for t in tr])
    full = np.array([t['full16_rmse'] for t in tr])
    assert np.all(tasks[donors] == tasks) and np.all(episodes[donors] != episodes)
    independent = module('final_independent_metrics', PREVIOUS / 'recheck.py')
    for x, expected in [(a, r['A']), (b, r['B']), *zip(c, r['C']['assignments'])]:
        for field, value in independent.metrics(x, k4, full, tasks).items():
            independent.close(value, expected[field])
        for task in sorted(set(tasks)):
            mask = tasks == task
            for field, value in independent.metrics(x[mask], k4[mask], full[mask], tasks[mask]).items():
                independent.close(value, expected['per_task'][task][field])
    comparisons = dict(A_minus_B={f: r['A'][f] - r['B'][f] for f in FIELDS},
        A_minus_C=partial['A_minus_C'],
        B_direction_reversed_reliable_auroc=1 - r['B']['reliable_auroc'],
        A_K4_stronger_than_B_task_count=sum(r['A']['per_task'][t]['rho_k4'] > r['B']['per_task'][t]['rho_k4'] for t in set(tasks)))
    save(HERE / 'COMPARISONS.json', comparisons)

    def f(value):
        return 'NA' if value is None else f'{value:.6f}'

    def table(headers, fields):
        lines = ['| Signal | ' + ' | '.join(headers) + ' |', '|---|' + '---:|' * len(headers)]
        for name, key in [('A: Future → Real', 'A'), ('B: Current → Real', 'B')]:
            lines.append('| ' + ' | '.join([name, *[f(r[key][v]) for v in fields]]) + ' |')
        lines.append('| ' + ' | '.join(['C: Wrong Future → Real', *[
            f"{f(r['C']['metrics'][v]['mean'])} ± {f(r['C']['metrics'][v]['std'])}" for v in fields]]) + ' |')
        return '\n'.join(lines)

    lines = ['# Future-KV specificity audit — final results', '',
        '**Specificity: PASS (descriptive, within this frozen cohort and the tested controls).**', '',
        'Matched Future→Real is substantially stronger than Current→Real and same-task wrong-episode Future→Real. '
        'The association survives task demeaning and the full16 label. These results support pairing-specific '
        'future-realization consistency beyond the tested generic-drift control; they do not prove causality or deployment safety.', '',
        '## Setting and labels', '',
        'All 372 adjacent E16 transitions from 408 frozen planning states, 36 episodes, 12 tasks and four LIBERO suites. '
        'The 33 successful and three failed episodes are all retained. Fixed layer19 (zero-based), V, all 98×3072 entries, '
        'relative L2 with the next-current norm as denominator; no new layer search, environment rerun or classifier.', '',
        '- A: D(future1(t), current(t+16)).',
        '- B: D(current(t), current(t+16)).',
        '- C: D(future1(j), current(t+16)), where j is from the same task but a different episode.', '',
        'A/C average four scalar distances for future-noise seeds71–74. B uses current seed71. '
        'C uses 64 fixed assignment seeds1000–1063, sampling eligible donor transitions uniformly with replacement '
        '(not a bijective shuffle). Every wrong pair is same-task and cross-episode. C reports the mean and sample SD '
        'of 64 separately computed metrics, not a metric of averaged C scores. SD is not a confidence interval.', '',
        'K4 is the normalized seven-dimensional action RMSE between old[16:20] and new[:4]; full16 compares '
        'old[16:32] with new[:16]. Reliable means strictly K4 < 0.1: 298 reliable / 74 stale. '
        'Distances have the declared stale-positive direction; classification uses negative distance for reliable '
        'and positive distance for stale. Task demeaning subtracts within-task raw means before computing Spearman.', '',
        '## Main comparison — identical 372 transitions', '',
        table(['K4 rho', 'Task-demeaned rho', 'Reliable AUROC', 'Reliable AP'],
              ['rho_k4', 'task_demeaned_rho_k4', 'reliable_auroc', 'reliable_ap']), '',
        'The reliable-class prevalence is 0.801075; a high reliable AP alone is therefore insufficient evidence. '
        'The correlations, AUROC, and stale-class AP provide complementary checks.', '',
        '## Full16 and stale-class metrics', '',
        table(['Full16 rho', 'Task-demeaned full16 rho', 'Stale AUROC', 'Stale AP'],
              ['rho_full16', 'task_demeaned_rho_full16', 'stale_auroc', 'stale_ap']), '',
        'Stale prevalence is 0.198925. Reliable/stale AUROCs agree because both score direction and positive class are reversed.', '',
        '## Per-task direction', '',
        '| Task | Transitions | A K4 rho | B K4 rho | C K4 rho (mean ± SD) |',
        '|---|---:|---:|---:|---:|']
    for task in sorted(set(tasks)):
        cs = r['C']['per_task'][task]['rho_k4']
        lines.append('| ' + ' | '.join([task, str(r['A']['per_task'][task]['n']),
            f(r['A']['per_task'][task]['rho_k4']), f(r['B']['per_task'][task]['rho_k4']),
            f"{f(cs['mean'])} ± {f(cs['std'])}"]) + ' |')
    lines += ['', 'A has 11 positive and one negative task-level correlation; B has six positive and six negative. '
        'C has 5.03125 ± 1.60326 positive, 6.93750 ± 1.57233 negative, and 0.03125 ± 0.17537 zero correlations '
        'per assignment, with none undefined. A exceeds B in 9/12 tasks, not every task: B exceeds A in '
        'libero_goal/task2, libero_object/task2 and libero_spatial/task2. A is slightly negative on libero_goal/task2.', '',
        '## Interpretation', '',
        f"A−B: K4 rho {comparisons['A_minus_B']['rho_k4']:.6f}, demeaned rho "
        f"{comparisons['A_minus_B']['task_demeaned_rho_k4']:.6f}, reliable AUROC "
        f"{comparisons['A_minus_B']['reliable_auroc']:.6f}, reliable AP "
        f"{comparisons['A_minus_B']['reliable_ap']:.6f}.", '',
        'B has a modest inverse association, not literally zero information. Even reversing B’s direction yields '
        f"AUROC {comparisons['B_direction_reversed_reliable_auroc']:.6f}, below A’s {r['A']['reliable_auroc']:.6f}. "
        'The tested generic state-drift distance does not reproduce A’s strong positive association.', '',
        'Wrong pairing largely removes the pooled and task-demeaned association. Across all 64 assignments, '
        f"C’s maximum K4 rho is {r['C']['metrics']['rho_k4']['max']:.6f} and maximum reliable AUROC is "
        f"{r['C']['metrics']['reliable_auroc']['max']:.6f}, both below A. These are randomization descriptors, not formal p-values.", '',
        'PASS reflects agreement across pooled, task-demeaned, full16 and classification comparisons, plus mostly '
        'consistent task-level direction. It does not assert universal task-level superiority. The fixed layer was '
        'previously selected on this cohort, transitions within episodes are dependent, and no held-out validation '
        'or population confidence interval is claimed. The signal requires current(t+16), so this is an association '
        'audit at realization time, not proof that it can be computed prospectively at t.', '',
        '## Missing36 supplement and execution', '',
        'Job pt-4zo5ysvz succeeded at 2026-09-25 20:54:40 +08:00, runtime 6m37s, one H100 80GB HBM3, '
        'torch2.7.1+cu128/CUDA12.8, SPOT, zero retries. The original BF16 compiled, first-frame-causal joint '
        'three-slot path was retained: H32/N10/shift5, action seed42, future seed71. '
        '36 measured calls plus three warmups completed 390 Action-DiT evaluations; no environment or training steps.', '',
        'Per explicit user instruction, the 36 missing episode-initial current caches were extracted without '
        'existing-state overlap controls or old action/KV numerical equivalence gates. Only these 36 B entries were '
        'filled. The original 336 B values, A/C scores and action-derived labels are unchanged. The supplement has '
        'separate compiled-process provenance; cross-process bitwise equivalence is not claimed. The original 336-pair '
        'matched-subset results show the same qualitative ordering, without using supplemented sources.', '',
        '## Verification and artifacts', '',
        'Frozen source/model/input provenance, all 36 supplement-file hashes and state identities, tensor '
        'shape/dtype/finiteness, lossless serialization and 36 next-current reference bundle hashes were checked. '
        'The collector verified unchanged existing B values. Publication rechecked all A/B and 64 C aggregate and '
        'per-task statistics with the independent implementation, all 23,808 donor constraints, and exact A/C '
        'summary preservation. No numerical overlap replay gate was reintroduced.', '',
        '- `FULL_SUMMARY.json`: numerical collection, all main/per-task metrics and every C assignment; its scientific-review flag reflects the pre-review collection stage.',
        '- `COMPARISONS.json`: A−B, A−C, and the direction-reversed B AUROC check.',
        '- `complete_B.npz`: all 372 B values, ordered transition keys and a 36-entry supplement mask.',
        '- `REVIEW_COMPLETE.json`: reviewed verdict, requirement checklist and artifact hashes.',
        '- Original A/C scores and donor identities: `../future_kv_specificity_20260925_v1/cpu_v1/fixed_scores.npz`.',
        '- Raw supplement: `/data/ckpt/FastWAM/audits/20260925_future_kv_missing36_v1`.', '']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines))
    save(HERE / 'REVIEW_COMPLETE.json', dict(specificity='PASS', scientific_review_complete=True,
        scope='Descriptive frozen-cohort specificity under the user-revised missing36 supplement policy',
        transitions=372, recovered_initial_current=36, untouched_B=336, A_C_unchanged=True,
        fixed_signal='l19/V/relative_l2', wrong_pair_assignments=64, same_task_different_episode_checks=23808,
        all_aggregate_and_per_task_statistics_independently_checked=True,
        environment_steps=0, training_steps=0, overlap_controls=0, exact_replay_gate=False,
        requirements=dict(A_B_C=True, K4_and_demeaned_rho=True, full16_rho=True,
            both_class_AUROC_AP=True, per_task_signs=True, wrong_pair_mean_std=True,
            matched_full_cohort=True, compact_main_table=True, reviewed_verdict=True),
        artifacts={name: sha(HERE / name) for name in ('RESULTS.md', 'FULL_SUMMARY.json',
            'COMPARISONS.json', 'complete_B.npz', 'JOB_COMPLETE.json', 'collect_missing.py', 'publish_results.py')},
        limitations=['in-sample layer selection', 'dependent transitions', 'separate-process supplement without overlap equivalence',
            'some task-level exceptions', 'signal requires future-realized current KV']))
    print('SPECIFICITY_REVIEW_COMPLETE: PASS; 372 transitions; all requested metrics verified')


if __name__ == '__main__':
    main()
