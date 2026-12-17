# Current-feature to N* audit protocol

## Question and fixed data

This audit tests whether the proper Action-DiT NFE, `N*`, can be predicted from representations already available at the current control state. The target is the unchanged Experiment-C label at action RMSE tolerance `delta=.01`. It reuses exactly 295 saved states from 37 episodes and 12 `(suite, task_id)` groups across the first three tasks of each LIBERO suite. It does not recreate environments or rerun the NFE oracle.

## Feature capture

The current Video-DiT input is the absolute current-state `Z_t^video`, never a temporal difference. The primary Video probe concatenates layer-14 V mean, layer-22 V mean, and layer-29 post-hidden mean. These three vectors were selected before this prediction audit from the completed temporal-drift audit. Individual vectors are exploratory diagnostics.

The Action-DiT capture is opt-in and observational. During the ordinary NFE10 inference replay, the first Action-DiT evaluation at scheduler timestep 1000 (`sigma=1`) uses the same saved observation, conditioning, proprioception, and initial Gaussian noise as the stored NFE10 baseline. Post-hidden token means are retained at layers 0, 7, 14, 22, and 29. The first predicted velocity retains only per-action-dimension mean, standard deviation, RMS, and maximum absolute value. Full Action tokens are never written. Each replayed final action must match the saved NFE10 action with normalized-action RMSE at most `0.001`.

## Prediction protocol

All headline metrics use 12-fold leave-one-task-out evaluation. Every state and episode from the held-out `(suite, task_id)` is absent from training. Feature standardization is fit on the outer training tasks only. Ridge strength is selected from `{.01, .1, 1, 10, 100}` using deterministic three-fold task-grouped CV within the other 11 tasks. Predictions are rounded to the nearest integer and clipped to `[1, 10]` only for discrete metrics; Spearman uses the continuous prediction.

Primary comparisons are:

- global fixed training-median N and fixed N=10 controls;
- normalized proprioception;
- selected current Video-DiT concatenation;
- first Action-DiT five-layer concatenation;
- an exploratory Video+Action concatenation.

The required metrics are exact N accuracy, mean absolute N error, Spearman correlation, under-prediction rate, and over-prediction rate. Coarse classes are easy `N<=4`, medium `5<=N<=7`, and hard `N>=8`; coarse accuracy and macro-F1 are also reported. Aggregate, task-macro, and each held-out task's results are preserved. Paired task bootstrap intervals compare the main representations.

This audit trains only lightweight linear ridge probes. It does not change policy weights, implement a selector, set a deployment threshold, or add adaptive sampling.

