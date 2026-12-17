# Pre-Action difficulty audit — archived l19/V stage

**Provisional pre-Action difficulty signal: WEAK. Incremental information: PARTIAL.**
This is a single-layer archive-first result, not the completed layer-wise search.

The best of six prespecified l19/V statistics is **mean pairwise cosine distance
between current spatial tokens**. It adds a small task-held-out improvement beyond
s, but does not substantially remove task dependence. Participation rank has a
higher marginal rho and better sign consistency, yet does not improve the ridge
probe beyond s. Marginal correlation is not the same as incremental information.

## Data, availability and protocol

Reuse the exact772 states /28 tasks /84 episodes, frozen s and primary delta0.01
N* labels. Current l19/V tensors are98x3072 BF16. They originate in Video-DiT
prefill **before** the Action-DiT loop, although the old archive exports the cache
afterward. The causal mask prevents current tokens attending future-noise tokens;
the action loop reads the cache without updating it. No first-step Action-DiT
token-dispersion feature is used. This analysis made **zero new Action-DiT calls,
zero Video-DiT prefills and zero environment steps**; it only read archived tensors.

Other layers' complete current K/V/hidden tensors are not in this archive.
Do not extrapolate this result to all Video-DiT layers. A further layer-wise
prefill-only extraction, if authorized, must still use zero Action-DiT calls.

Use fixed-alpha1 ridge, train-only standardization and28 leave-one-task-out folds.
For selection-aware evaluation, each outer fold selects among the six video
features using inner task-held-out macro MAE on the27 training tasks. Cosine
dispersion wins **28/28** outer training selections. No final allocator is fitted
on all data, no closed-loop test is run, and predictions remain continuous/unclipped.

## Every candidate

Std is population std. Spectral complexity is centered-Gram participation ratio,
not entropy rank. Signs are raw feature signs; no label-driven sign flip.

| Current l19/V statistic | Pooled rho | Task-demeaned rho | Positive / negative tasks | s+c macro task MAE |
|---|---:|---:|---:|---:|
| Token dispersion | 0.046 | −0.012 | 15 / 13 | 1.3507 |
| **Cosine dispersion** | **0.286** | **0.231** | **21 / 7** | **1.3318** |
| Mean token norm | −0.0002 | −0.088 | 12 / 16 | 1.3540 |
| Std token norm | 0.043 | 0.074 | 14 / 14 | 1.3546 |
| CV token norm | 0.074 | 0.178 | 18 / 10 | 1.3608 |
| Participation rank | 0.294 | 0.342 | 26 / 2 | 1.3533 |

All task correlations are defined/nonzero. Cosine dispersion correlates with s
at0.241; its within-task rho median is0.369. Full task rows are in
[per_task_correlations.csv](analysis_v1/per_task_correlations.csv).

## Task-held-out incremental performance

The following c is selected **inside** each training fold; here every fold selects
cosine dispersion. Lower MAE/RMSE is better; task-macro MAE is the primary measure.

| Inputs | Macro task MAE | Pooled MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| s only | 1.3528 | 1.3976 | 1.6862 | 0.2158 |
| c only | 1.4756 | 1.5167 | 1.8694 | 0.0361 |
| s+c | 1.3318 | 1.3736 | 1.6608 | 0.2392 |

Adding c reduces macro MAE by **0.0210 steps (1.55%)**; it improves20 tasks and
worsens8. This is a small incremental effect, not enough evidence for a universal
compute rule or for identifying c as intrinsic planning difficulty.

## Does it reduce task heterogeneity at fixed s?

The original five s bins are unchanged. Raw N* variance cannot change when adding
a feature. Compare out-of-task residuals within the **same task/bin cells**;
task-mean spreads include cells with>=3 states, as in the previous audit.

| s bin | Raw N* variance | Raw task-mean N* spread | Residual variance: s → s+c | Task-mean residual spread: s → s+c |
|---|---:|---:|---:|---:|
| 1 | 2.190 | 3.429 | 2.133 → 2.169 | 3.520 → 3.311 |
| 2 | 3.162 | 3.250 | 3.099 → 2.968 | 3.326 → 3.062 |
| 3 | 2.815 | 4.300 | 2.861 → 2.688 | 4.350 → 4.055 |
| 4 | 2.775 | 2.833 | 2.857 → 2.817 | 2.670 → 2.791 |
| 5 | 3.114 | 3.381 | 3.177 → 3.109 | 3.764 → 3.636 |

Task-mean residual spread decreases in4/5 bins, but modestly; bin4 worsens.
Residual variance also improves in4/5 bins, with bin1 worsening. Descriptive
cosine-tertile splits show increasing mean N* in bins1–4; bin5 is non-monotonic
(low/middle/high c means7.515/6.690/8.156). These splits have different task mixtures
and support and are not a calibrated2D allocator. All15 cells, counts and variances
are in [descriptive_2d.csv](analysis_v1/descriptive_2d.csv).

## Cheap old-tail controls

| Control | Pooled rho | Task-demeaned rho | Positive / negative tasks | s+control macro MAE |
|---|---:|---:|---:|---:|
| Mean first-difference L2 | 0.451 | 0.435 | 26 / 2 | 1.3019 |
| Mean second-difference L2 | 0.544 | 0.317 | 28 / 0 | 1.3432 |

First-order old-tail variation improves macro MAE by0.0509 (3.76%), more than
the archived video candidate. Controls were not eligible for primary-video
feature selection and do not establish current-state intrinsic difficulty.

## Limits and next step

Only l19/V is covered. States within episodes are dependent; no significance or
causality claim is made. Current features still require Video-DiT prefill and
statistic computation in deployment, even though they cost zero Action-DiT NFE.
The full user objective remains open pending layer-wise coverage and final review.
