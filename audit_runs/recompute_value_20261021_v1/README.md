# Whole-layer recomputation-value experiment

Test whether video/world information predicts the final-action impact of reusing
a whole-layer residual beyond site metadata and action-input changes.

Frozen original FastWAM source/checkpoint: `../action_residual_acs_20261019_v1`.
RoboTwin, BF16, H32, N10, sigma shift 5. Production code and prior audits are untouched.

## Predeclared data and interventions

Development tasks: 0,1,3,4,6,7,9,10. Their episode-rank-0 states train the probes (24
states); episode-rank-1 states select regularization (24). Tasks 2,5,8,11 supply
24 states excluded from this experiment's fitting and selection. They are only
collected after the fitted models are sealed. These are historical research
inputs and prior exploratory analysis has seen all tasks; do not call this a
pristine blind test or claim the WAM itself was not trained on these tasks.

Each state: layers 4/9/14/19/24/29 × steps 3/6/9 × valid cache ages 1/2/4,
all zero-based, gives 48 independent whole-layer interventions. Each intervention
replaces only that layer at that step with its full-trajectory residual from the
specified earlier step. All subsequent computations continue normally with the
same initial noise and video KV. Final action RMSE relative to native is the label.
Total: 3456 labels. Also run 1296 age-zero controls (18/state): compute the current
residual and reconstruct `input + (output - input)` to measure BF16 subtract/add
effects. Do not confuse this floor with semantic cache sensitivity.

The previous 108 single-layer interventions are an exploratory pilot only. They
are not mixed into new fitting or used to choose held-out-task hyperparameters.

## Information comparison

- A: one-hot candidate site plus layer, step and cache age.
- B: A plus pre-layer hidden/query drift and cached residual magnitude.
- C: B plus fixed video K/V statistics and a deterministic 32-key query probe.
- C_shuffled: same C capacity, but world features permuted within site and split.
- Oracle cosine: A plus current-vs-cached residual cosine loss.
- Oracle strong: A plus cosine loss, relative L2, absolute RMSE, norm ratio.

Only oracle groups use the current residual. Deployable-feature groups use no
current full attention or layer output. Current query computation and sparse
video-key probing have costs; this study does not claim they are free.

Each probe has three fixed seeds, 64 fixed nonlinear random features plus an
intercept per seed, and identical learned coefficient count. Fit ridge weights
and normalizers on train only, choose among four regularizers on validation only.
Main WAM weights stay frozen. This is lightweight predictor fitting, not a
training-free policy. Negative findings are limited to these features/models.

Report pooled and within-site rank correlations, log-error prediction, per-task
B-vs-C results, shuffle controls, low-risk half selection and explicit mismatch
cases using train-only within-site quartile thresholds. Low-risk half selection
is offline ranking, not an executable schedule.

## Combined trajectory check

Actually execute sequential A/B/C decisions on validation and held-out states.
At each of steps 3/6/9, skip exactly three of the six candidate layers, using the
last computed residual (age one because intervening steps are dense). Predict
from the current perturbed trajectory, with train-median thresholds and explicit
budget forcing. Log all decisions. All three skip exactly 9/300 layer calls.

This is a small-budget interaction check, not a Global50 comparison. It does not
reuse the previous all-task ACS schedule and does not establish latency or SR.
Predictor and probe overhead is unoptimized and not included in a speed claim.
No further expensive deployment/SR jobs are automatically triggered by results.

## Correctness and operation

CPU tests cover allowed features, within-site shuffling, fitted-model serialization,
fixed predictor capacity, masked queries, BF16 reconstruction, explicit anchor
selection, deterministic reset and exact sequential budgets. GPU collection
requires bitwise native trace equivalence, pre-decision/native query equality,
unchanged native outputs after interventions, finite labels, and repeated policy
equivalence. Outputs and source are hashed; completed states have receipts.

One authorized spot job in computing-cluster-01e-02, 1 GPU / 8 CPU / 128 GiB,
at most 3 hours, no automatic retry. Attempt and log names use UUIDs. Do not
resubmit if CREATE_ATTEMPT.json exists; recover the ID by exact display name.
