# Pre-Action difficulty audit — fixed CPU analysis protocol

Reuse exactly the reviewed 772-state /28-task /84-episode cohort, the existing
s=l19/V/future-real relative-L2 (mean of seeds71–74), and primary delta0.01
conservative N* labels from the completed prior-guided sweep. No Action-DiT call,
environment step, GPU extraction, classifier deployment or closed-loop run.

## Available representations and pre-action boundary

The held-out archive contains current l19/V spatial tokens, shape98x3072, BF16,
current seed71, plus future tokens. It does not store other layers' complete
current hidden/K/V tensors. Use **only current**, never future values as c.
Limit conclusions to this archived layer/representation; this is not an all-layer
search or a test of every possible pre-action signal. Other layers would require
additional prefill-only extraction and are not silently reconstructed with action calls.

In the pinned model, video KV is computed by prefill before the Action-DiT loop.
The current slot uses first_frame_causal and cannot attend future-noise slots;
the archive exports the cache after the loop but its source is pre-action.
These are Video-DiT V tokens, not first-step Action-DiT dispersion. Existing traces
also verify current V is unchanged across future seeds. No assertion that zero
Action-DiT NFE means zero Video-DiT work or zero feature-computation latency.

## Small fixed candidate family

Compute in float64 from the archived values, with population std (ddof=0):

1. token_dispersion: mean over channels of token-axis standard deviation.
2. cosine_dispersion: mean off-diagonal pairwise cosine distance, using the
   normalized-token sum identity instead of constructing all channel-wise pairs.
3. token_norm_mean: mean spatial-token L2 norm.
4. token_norm_std: standard deviation of spatial-token L2 norms.
5. token_norm_cv: token_norm_std/token_norm_mean.
6. participation_rank: centered token Gram G=(H-mean_tokens(H))(H-mean_tokens(H))^T;
   (trace G)^2 / sum(G^2). This is a participation-ratio effective rank, not
   entropy effective rank. It uses a98x98 Gram matrix, no full3072x3072 covariance/SVD.

If a denominator is zero, use the explicit limits in feature_defs.py and record
degeneracy. No tuned epsilon or sign selection. No extra transforms/feature zoo.
Optional controls, not candidates for the primary Video-DiT family: mean L2 norm
of first and second finite differences of the previous normalized16x7 action tail.

## Descriptive association

For all six candidates and both controls, report pooled Spearman, raw-task-demeaned
Spearman and every task's rho, positive/negative/zero/undefined counts. Signs are
raw feature signs; don't flip features using held-out labels. Report relation to s
as context, not as a substitute for incremental prediction.

## Task-held-out prediction and candidate selection

Use ridge regression with intercept, fixed alpha=1, continuous unclipped N* output.
Fit standardization on training states only; constant columns receive scale1.
Training is state-weighted; primary evaluation is macro task MAE, with pooled
MAE/RMSE/R2 and per-task differences also reported. No task IDs as model inputs.

For each fixed c, leave one entire task out (28 outer folds) for s-only, c-only
and s+c. Candidate-level results are an exploratory comparison, not an unbiased
assessment after choosing the best row.

Primary selection-aware evaluation: nested leave-one-task-out. For each outer
held-out task, select c from the **six Video-DiT statistics only**, minimizing
inner leave-one-task-out macro MAE of s+c on the27 training tasks. Fixed candidate
order breaks exact ties. Refit on all27 training tasks and evaluate held-out task.
Use that same selected c for c-only. Never access outer labels during selection.
Report selection frequency; do not pretend different fold winners are one fixed c.
No all-data final allocator is trained or saved. The globally best fixed candidate
is named only as an exploratory signal, alongside honest nested performance.

## Within-s diagnostic

Keep the previous five frozen s bins. First report actual N* variance and task-mean
range in each bin (task/bin cells with>=3 states, same rule as the prior audit).
Actual N* variation cannot change merely by adding a feature.

Assess explainable spread via out-of-task residuals N*-prediction: compare s-only
against nested-selected s+c within the **same bins and same eligible task cells**.
Report residual variance and max-minus-min task-mean residual range, improvements
and regressions. Also display descriptive2D bins for the named fixed candidate:
global feature-only tertiles crossed with existing s bins; show state/task counts,
mean N*, variance and task-mean range. Sparse cells and narrower-support selection
must not be mistaken for improved task invariance. No causal difficulty claim.

## Deliverables and interpretation

Short English RESULTS.md: strongest archived pre-action candidate; all candidate
correlations; s/c/s+c comparisons; task-held-out and nested-selection performance;
within-s heterogeneity; controls; verdict STRONG/USEFUL/WEAK and incremental
information YES/PARTIAL/NO. Retain feature arrays, input hashes, all OOF predictions,
fold membership/selection evidence, per-task/bin tables and CPU tests.

Judgment considers incremental out-of-task accuracy, sign consistency, candidate
selection stability and residual task heterogeneity jointly. No post-hoc numeric
verdict cutoff. Correlation alone does not establish intrinsic planning difficulty.
