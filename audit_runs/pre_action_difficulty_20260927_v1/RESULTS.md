# LIBERO pre-Action difficulty signal audit

Status: complete; all-layer extraction, independent numerical reviews and 21 CPU tests passed.

## Conclusion

**Pre-Action difficulty signal: WEAK. Incremental information beyond s: NO
(not robustly demonstrated by the task-held-out layer/feature search).**

Several current-Video features correlate with oracle compute, but the apparent
best fixed feature does not translate into reliable improvement when its selection
is also held out by task. This is not evidence that all possible pre-Action
signals are uninformative, or a proof of intrinsic planning difficulty.

## Setting and strongest candidates

Reused 772 frozen states / 28 tasks / 4 suites, the original reliability signal s,
and prior-guided oracle N* at delta=0.01. No environment rerun or new action sweep.
Tested six training-free statistics on current-slot V at every Video-DiT layer
(0–29): token dispersion, cosine dispersion, token-norm mean/std/CV, and centered
Gram participation rank. Each current representation has 98×3072 values.
The frozen s–N* Spearman remains 0.481.

The strongest **fixed-candidate incremental comparison**, chosen retrospectively,
is **l28/V token dispersion**: mean over channels of population token standard deviation.
Its pooled Spearman is 0.341, raw-task-demeaned Spearman 0.212, with positive
correlations on 21/28 tasks. The best pooled association instead is l21/V norm-CV
(0.382; demeaned 0.386; 27/28 positive); the best demeaned association is l21/V norm
std (0.415; pooled 0.364; 28/28 positive). Correlation alone is not incremental value.

## Task-held-out prediction

Ridge alpha=1; train-only standardization; state-weighted fitting and macro-task
MAE evaluation. Every outer fold holds out one whole task. Its layer/statistic is
chosen using inner leave-one-task-out on the remaining 27 tasks, across all 180
primary candidates. Predictions are continuous and unclipped. No final allocator was trained.

| Input | Macro-task MAE ↓ | Pooled MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| s only | 1.3528 | 1.3976 | 1.6862 | 0.2158 |
| Selected c only | 1.5470 | 1.5690 | 1.9253 | −0.0224 |
| s + selected c | 1.3761 | 1.4243 | 1.7252 | 0.1791 |

Combined macro-MAE **worsens 1.72%**; 13 tasks improve and 15 worsen. Selection is
unstable: l28 dispersion in 15 folds, l08 dispersion in 8, l09 norm std in 4,
l21 norm CV in 1.

If l28 dispersion were fixed beforehand, its c-only / s+c macro-MAEs would be
1.4196 / 1.3029 (3.68% below s-only). But l28 was identified using this cohort's
results; that favorable number is exploratory, not an honest estimate of the
feature-search procedure. The earlier l19-only result (1.55% gain) likewise does
not establish that searching all layers generalizes.

## Heterogeneity within the original s bins

Raw label spread cannot change when a feature is added. Compare heldout residuals
N*−prediction on identical task cells (at least 3 states/task/bin).

| s bin | States | Raw N* variance | Raw task-mean spread | Residual variance: s → s+c | Task-mean residual spread: s → s+c |
|---|---:|---:|---:|---:|---:|
| 1 | 155 | 2.190 | 3.429 | 2.133 → 2.127 | 3.520 → 3.346 |
| 2 | 154 | 3.162 | 3.250 | 3.099 → 3.045 | 3.326 → 3.588 |
| 3 | 154 | 2.815 | 4.300 | 2.861 → 3.038 | 4.350 → 4.437 |
| 4 | 154 | 2.775 | 2.833 | 2.857 → 3.000 | 2.670 → 3.032 |
| 5 | 155 | 3.114 | 3.381 | 3.177 → 3.579 | 3.764 → 4.847 |

Task-mean residual spread improves in only 1/5 bins; variance in 2/5. Thus the
cross-task heterogeneity is **not reliably reduced**.

Descriptively, low→high l28-dispersion tertiles have mean N* of 4.51→5.42,
5.35→6.47, 5.47→6.31, 6.61→7.11, 6.90→7.72 across the five s bins. There is apparent
low/high separation, but middle tertiles are non-monotonic in bins 3/4, support and
task mix differ, and the heldout residual results above do not corroborate a
task-invariant predictor.

## Controls, compute and evidence

Old-tail first variation remains a useful **control**, not the primary current-state
signal: rho 0.451, demeaned 0.435, 26/28 positive, fixed s+control macro-MAE 1.3019
(3.76% improvement). Second variation gives 1.3432 (0.71% improvement). Neither was
eligible for primary layer/statistic selection; these comparisons do not establish
intrinsic current-state difficulty.

Job pt-z6sigu7w succeeded on one H100 80GB: 775 Video prefills including 3 warmups,
**zero Action-DiT NFE**, zero environment steps, no final allocator or closed-loop.
The opt-in return precedes action scheduling; independent runtime guards forbid
Action-DiT entrypoints. Archived l19 tensors are reused. Fresh l19 differs by
relative-L2 0.00719–0.00905; this drift is recorded, not used to replace s or N*.
All archived observation latents matched exactly. No new measured compile graphs.

Full 182-candidate and per-task tables: [candidate summary](all_layers/analysis_v1/candidate_summary.csv),
[per-task correlations](all_layers/analysis_v1/per_task_correlations.csv),
[nested task errors](all_layers/analysis_v1/nested_per_task.csv),
[bin diagnostics](all_layers/analysis_v1/within_s_bins.csv),
[descriptive 2D cells](all_layers/analysis_v1/descriptive_2d.csv).
Protocol: [all-layer plan](all_layers/frozen_v1/PROTOCOL.md).
Independent evidence: [all-layer tensor review](all_layers/FEATURE_REVIEW.json),
[statistical review](all_layers/STATISTICAL_REVIEW.json),
[CPU tests](all_layers/CPU_TESTS.json), [successful job](all_layers/JOB_COMPLETE.json).
