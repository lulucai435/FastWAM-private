# Fast-WAM first-step training-free difficulty score audit

## Answer

The strongest predeclared natural scalar is `token_dispersion_l29` with global Spearman rho=0.618, task-macro rho=0.553, and same-sign direction in 11/12 finite task correlations. Under the predeclared interpretation guide this is **strong**.
This is strong and stable enough to justify a separate training-free N-rule study; no rule is fit here.
The existing learned hidden-feature ridge reference remains rho=0.676; it is a reference ceiling, not refit in this audit.

## Ranked predeclared scores — primary delta=.01

| rank | score | family | global rho | task-macro rho | same-sign tasks | task bootstrap 95% CI | AUROC N*>=8 aligned |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | token_dispersion_l29 | hidden | 0.618 | 0.553 | 11/12 | [0.394, 0.686] | 0.744 |
| 2 | clean_first_diff_rms_all | clean_action | 0.618 | 0.543 | 11/12 | [0.372, 0.686] | 0.743 |
| 3 | clean_first_diff_rms_arm | clean_action | 0.555 | 0.529 | 11/12 | [0.369, 0.657] | 0.653 |
| 4 | clean_second_diff_rms_all | clean_action | 0.552 | 0.467 | 11/12 | [0.303, 0.600] | 0.731 |
| 5 | depth_cosine_distance_sum | depth_change | -0.543 | -0.562 | 12/12 | [-0.652, -0.461] | 0.794 |
| 6 | depth_relative_l2_sum | depth_change | -0.523 | -0.560 | 12/12 | [-0.654, -0.448] | 0.768 |
| 7 | clean_second_diff_rms_arm | clean_action | 0.513 | 0.517 | 12/12 | [0.412, 0.617] | 0.703 |
| 8 | velocity_temporal_diff_rms | velocity | 0.495 | 0.456 | 11/12 | [0.326, 0.565] | 0.759 |
| 9 | clean_first_diff_rms_gripper | clean_action | 0.492 | 0.374 | 11/12 | [0.209, 0.527] | 0.738 |
| 10 | clean_second_diff_rms_gripper | clean_action | 0.473 | 0.363 | 11/12 | [0.192, 0.515] | 0.727 |
| 11 | token_dispersion_l22 | hidden | 0.467 | 0.452 | 12/12 | [0.337, 0.562] | 0.644 |
| 12 | token_dispersion_l14 | hidden | 0.388 | 0.343 | 10/12 | [0.208, 0.458] | 0.613 |
| 13 | clean_rms | clean_action | -0.230 | -0.409 | 11/12 | [-0.553, -0.239] | 0.698 |
| 14 | hidden_rms_l7 | hidden | -0.184 | -0.187 | 10/12 | [-0.379, 0.031] | 0.549 |
| 15 | hidden_rms_l29 | hidden | 0.153 | 0.082 | 7/12 | [-0.022, 0.194] | 0.508 |
| 16 | hidden_rms_l0 | hidden | -0.151 | -0.140 | 8/12 | [-0.339, 0.056] | 0.488 |
| 17 | hidden_rms_l14 | hidden | -0.124 | -0.176 | 7/12 | [-0.356, -0.005] | 0.558 |
| 18 | token_dispersion_l7 | hidden | 0.075 | 0.121 | 8/12 | [-0.023, 0.266] | 0.585 |
| 19 | velocity_rms | velocity | 0.056 | -0.016 | 7/12 | [-0.212, 0.167] | 0.507 |
| 20 | hidden_rms_l22 | hidden | 0.039 | -0.063 | 5/12 | [-0.237, 0.117] | 0.461 |
| 21 | velocity_mae | velocity | -0.038 | -0.082 | 7/12 | [-0.258, 0.098] | 0.530 |
| 22 | velocity_std | velocity | 0.015 | -0.035 | 7/12 | [-0.208, 0.131] | 0.493 |
| 23 | velocity_max_abs | velocity | -0.009 | -0.066 | 6/12 | [-0.207, 0.075] | 0.482 |
| 24 | token_dispersion_l0 | hidden | -0.001 | 0.112 | 4/12 | [-0.070, 0.286] | 0.537 |

## Protocol and invariants

All 24 candidates above were declared before inspecting their N* relationships. They are direct scalar reductions of the already-required first sigma=1 Action-DiT forward. No predictor, projection, threshold, score combination, selector, or adaptive sampler is trained or implemented.
The first clean action is reconstructed through the released scheduler operation `scheduler.step(v, delta=-sigma, x_sigma)`. This follows the implementation's `x_next = x + v*delta` update and `training_target = noise - clean`; at sigma=1 it is `noise - velocity`.
Hidden token RMS and token dispersion are reduced in flight and full hidden tensors are never stored. Capturing statistics adds zero Action-DiT calls; the ordinary NFE10 replay still has exactly 10 backbone calls.

## Cross-task and suite stability

Per-task correlations for the top five scores are in `top_per_task_correlations.csv`; suite-pooled correlations are in `top_suite_correlations.csv`. These are required for interpreting pooled rho and expose sign reversals or suite dependence.

## Sensitivity and diagnostics

Complete delta=.005/.01/.02 results are in `scalar_sensitivity.csv`. Easy/medium/hard descriptive distributions are in `difficulty_bin_distributions.csv`; raw and relationship-aligned AUROC for N*>=6 and N*>=8 are in `auroc.csv`.

![Scores versus N*](top_scores_vs_nstar.png)

![Difficulty bins](top_score_difficulty_bins.png)

![Tolerance sensitivity](tolerance_sensitivity.png)

## Limitations

This is a one-checkpoint, one-noise-realization, 12-task diagnostic. Selecting the displayed top five is descriptive and does not make them confirmatory discoveries. AUROC direction alignment uses the global signed relationship only for interpretation; no deployment direction or threshold is fitted.
