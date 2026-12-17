# Current Video / first Action feature to N* audit

## Protocol

All reported predictions are out-of-task: each of 12 folds holds out one complete `(suite, task_id)` group, including all of its episodes and states. Standardization and three-fold inner task CV for ridge alpha are fit only on the other 11 tasks. There is no random state split.
The target is the unchanged Experiment-C N* at delta=.01. No NFE oracle was rerun. Current Video-DiT vectors are absolute current-state representations, not temporal drift. First Action-DiT vectors come from the normal NFE10 sampler's first sigma=1 forward using the saved baseline Gaussian noise.

## Main held-out-task results

| feature | exact acc | N MAE | Spearman | under | over | coarse acc | coarse macro-F1 | task-macro MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_train_median | 0.220 | 1.637 | NA | 0.410 | 0.369 | 0.590 | 0.247 | 1.635 |
| fixed_n10 | 0.027 | 5.285 | NA | 0.000 | 0.973 | 0.163 | 0.093 | 5.273 |
| proprio | 0.132 | 1.817 | -0.265 | 0.308 | 0.559 | 0.261 | 0.171 | 1.811 |
| video_selected_concat | 0.210 | 1.485 | 0.507 | 0.319 | 0.471 | 0.536 | 0.385 | 1.490 |
| action_layers_concat | 0.261 | 1.275 | 0.676 | 0.308 | 0.431 | 0.647 | 0.496 | 1.276 |
| video_action_concat | 0.254 | 1.369 | 0.618 | 0.312 | 0.434 | 0.590 | 0.435 | 1.371 |

## Main questions

**Q1 — yes, moderately useful:** current Video-DiT reaches held-out-task MAE 1.485 and Spearman rho 0.507, versus fixed-median MAE 1.637 and proprio MAE 1.817. It beats fixed median on 8/12 tasks (1 tie), although exact accuracy 0.210 and coarse accuracy 0.536 do not exceed every fixed-baseline metric.
**Q2 — yes, Action-DiT is substantially stronger:** first Action-DiT has MAE 1.275, rho 0.676, exact accuracy 0.261, and coarse accuracy 0.647. Action beats Video on 9/12 tasks; mean paired MAE difference is -0.213, with task-bootstrap interval [-0.423, -0.016] (negative favors Action).
**Q3 — yes, with imperfect transfer:** every reported prediction is for a completely unseen task. Video beats fixed median on 8/12 tasks and Action beats it on 9/12 tasks (1 tie). The combined probe has MAE 1.369 and rho 0.618, but does not improve on Action alone.
**Q4 — yes for continued lightweight offline selector work, no for deployment yet:** Action's rank/MAE/coarse signal and task consistency justify a lightweight selector prototype, but its 0.308 under-prediction rate is too high to justify an adaptive proper-N sampler without a conservative decision rule and a separate held-out validation set. This audit does not implement either.

## Feature definitions

The predeclared current Video probe concatenates layer-14 V mean, layer-22 V mean, and layer-29 post-hidden mean, selected from the prior drift audit without using the current prediction labels. Individual vectors are also reported. The Action probe concatenates post-hidden token means from structural quintiles 0, 7, 14, 22, and 29 at the first sigma=1 forward. First-velocity summary statistics are a secondary diagnostic. No full token tensor is stored.

Primary N* distribution: `{"10": 8, "2": 27, "3": 82, "4": 65, "5": 36, "6": 23, "7": 14, "8": 25, "9": 15}`.

![Main probe metrics](main_probe_metrics.png)

![Held-out predictions](held_out_prediction_scatter.png)

![Per-task MAE](per_task_mae.png)

## Limitations

There are only 12 task groups, and the same checkpoint/noise realization is used throughout. Inner task CV reduces tuning leakage but cannot create task diversity. Ridge is deliberately lightweight; failure does not prove the representations contain no nonlinear signal. Conversely, exploratory individual-layer comparisons are not corrected as confirmatory discoveries.
N* measures agreement with the NFE10 policy output, not task success or ground-truth action quality. Under-prediction is reported but no safety threshold or adaptive policy is tested.

Artifacts: `predictions.csv`, `fold_metrics.csv`, `aggregate_metrics.csv`, `task_metrics.csv`, `comparisons.json`, `summary.json`, and `verification.json`.
