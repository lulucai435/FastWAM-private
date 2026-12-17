# Fast-WAM feature-to-N* audit

## Result

At the primary delta=.01, the audit directionally supports the hypothesis that larger Video-DiT drift accompanies larger N*: the strongest predeclared signal was positive (rho=0.171, uncorrected p=0.00586). This is weak exploratory evidence rather than a confirmed discovery because correction across all 39 signals gives FDR q=0.146. Its task-macro bootstrap interval [0.071, 0.298] excludes zero, but the same signal weakens to rho=0.077 at delta=.005 and rho=0.059 at delta=.02.
The strongest exploratory Video-DiT drift signal was `video_l22_v_mean_relative_l2` with global Spearman rho=0.171, task-macro rho=0.181 (task bootstrap 95% interval [0.071, 0.298]), and positive within-task rho in 8/12 tasks.
The strongest cheap baseline was `pixel_mae` with rho=0.054; the Video-DiT signal is descriptively higher by 0.117, without a formal test of that difference. After rank-adjusting for task and the predeclared proprio/gripper/pixel controls, the best Video-DiT signal's descriptive partial rho was 0.137.
This is a feature-signal audit, not a trained selector or evidence that adaptive NFE improves closed-loop control. The strongest layer is reported as exploratory because all 30 predeclared Video-DiT signals were inspected.

## Data and invariants

Features were extracted for 295 unchanged Experiment-C states across 12 tasks. Drift analysis uses all 258 consecutive states; the first state in each of 37 episodes has no predecessor and is excluded only from drift correlations.
Primary N* is copied unchanged from the existing delta=.01 C_per_state.csv. Delta=.005 and .02 are sensitivity checks; no NFE oracle was rerun.
Normal full-NFE=10 inference was replayed only to expose already-computed Video-DiT prefill representations. No environment was created, no action was executed, no policy weight or default return value changed, and no adaptive NFE/selector was implemented.

The 30-layer Video-DiT was sampled at structural quintiles: layers 0,7,14,22,29. At each, token means of post-block hidden, K, and V (3072 dimensions each) were saved. These features are from the video branch but include normal text/proprio cross-conditioning, so they should not be called purely visual embeddings.

## Primary delta=.01 ranking

| signal | family | global rho | FDR q | task-adjusted rho | partial rho | macro task rho [95%] | positive tasks | AUROC N*>=6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| video_l22_v_mean_relative_l2 | video | 0.171 | 0.146 | 0.114 | 0.137 | 0.181 [0.071,0.298] | 8/12 | 0.564 |
| video_l14_v_mean_cosine | video | 0.158 | 0.146 | 0.100 | 0.076 | 0.153 [-0.002,0.311] | 8/12 | 0.551 |
| video_l22_v_mean_cosine | video | 0.144 | 0.204 | 0.077 | 0.112 | 0.132 [0.011,0.258] | 8/12 | 0.554 |
| video_l29_post_hidden_mean_cosine | video | 0.111 | 0.548 | -0.016 | 0.028 | 0.051 [-0.084,0.191] | 6/12 | 0.533 |
| video_l14_v_mean_relative_l2 | video | 0.106 | 0.548 | 0.041 | 0.039 | 0.090 [-0.061,0.249] | 7/12 | 0.522 |
| video_l22_k_mean_cosine | video | 0.095 | 0.548 | 0.074 | 0.078 | 0.067 [-0.085,0.218] | 7/12 | 0.555 |
| video_l22_k_mean_relative_l2 | video | 0.081 | 0.635 | 0.051 | 0.063 | 0.052 [-0.102,0.200] | 7/12 | 0.549 |
| pixel_mae | visual | 0.054 | 0.778 | -0.009 | NA | -0.011 [-0.178,0.164] | 7/12 | 0.497 |
| pixel_rmse | visual | 0.038 | 0.778 | -0.040 | NA | -0.076 [-0.276,0.132] | 6/12 | 0.496 |
| video_l14_k_mean_cosine | video | 0.038 | 0.778 | -0.046 | -0.035 | 0.034 [-0.080,0.156] | 7/12 | 0.503 |
| video_l14_k_mean_relative_l2 | video | 0.036 | 0.778 | -0.050 | -0.038 | 0.038 [-0.077,0.161] | 7/12 | 0.504 |
| wrist_pixel_rmse | visual | 0.036 | 0.778 | -0.045 | NA | -0.085 [-0.287,0.129] | 5/12 | 0.492 |
| video_l22_post_hidden_mean_cosine | video | 0.033 | 0.783 | 0.003 | 0.017 | 0.044 [-0.116,0.202] | 7/12 | 0.498 |
| raw_state_relative_l2 | proprio | 0.004 | 0.985 | -0.011 | NA | 0.008 [-0.149,0.185] | 5/12 | 0.517 |
| video_l0_v_mean_cosine | video | 0.001 | 0.985 | -0.118 | -0.124 | -0.076 [-0.159,0.006] | 5/12 | 0.497 |

![Layer matrix](video_layer_signal_matrix.png)

![Baseline comparison](video_vs_baselines.png)

![Best signal scatter](best_video_signal_scatter.png)

## Layer-complete and sensitivity results

All global signals (including negative and null results) are in `global_signal_summary.csv`; no layer was omitted after observing labels. Per-task and per-suite correlations are in `per_task_signal_summary.csv` and `per_suite_signal_summary.csv`. `per_state_drift.csv` contains both distance definitions for every layer/representation and every cheap baseline.

| tolerance | best video signal | global rho | task-macro rho | positive tasks | best baseline / rho |
|---:|---|---:|---:|---:|---:|
| 0.005 | video_l14_v_mean_cosine | 0.094 | 0.039 | 6/12 | pixel_mae / 0.120 |
| 0.01 | video_l22_v_mean_relative_l2 | 0.171 | 0.181 | 8/12 | pixel_mae / 0.054 |
| 0.02 | video_l22_k_mean_cosine | 0.083 | -0.030 | 6/12 | primary_pixel_rmse / 0.075 |

## Interpretation limits

Spearman and AUROC are univariate descriptive associations. Partial Spearman residualizes ranked signals and ranked N* against 11 task indicators plus normalized-proprio relative L2, raw gripper L2, and raw-pixel RMSE; it is not a learned selector and does not establish incremental causal information.
States within episodes are temporally correlated. The task-macro summary and task-level bootstrap reduce but do not eliminate this dependence. P-values receive Benjamini-Hochberg correction across the complete predeclared signal family per tolerance, but the audit remains exploratory.
Only one checkpoint, seed/noise realization, pooling rule, and 12 selected LIBERO tasks are covered. Mean pooling can hide localized token changes. N* itself measures closeness to this policy's NFE10 output, not task success, safety, latency, or ground-truth action quality.

Artifacts: [per-state drift](per_state_drift.csv), [global summary](global_signal_summary.csv), [per-task summary](per_task_signal_summary.csv), [per-suite summary](per_suite_signal_summary.csv), [machine summary](summary.json), and [independent verification](verification.json).
