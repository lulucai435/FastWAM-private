# Fast-WAM feature-to-N* audit protocol

This audit asks whether compact representations already computed in normal
Fast-WAM inference contain a simple signal for the existing Experiment-C N*.
It does not train an N selector, alter policy control, or implement adaptive NFE.

## Frozen data and labels

- Reuse the 12-task, 37-episode multi-task audit: 295 states with cold NFE1–10.
- Copy N* unchanged from the completed `C_per_state.csv`; delta=.01 is primary.
- Retain delta=.005 and .02 only as sensitivity analyses. Do not rerun the oracle.
- Extract features for all 295 states. Drift analyses use 258 states because the
  first audited state in each of 37 episodes has no preceding replanning cycle.

## Feature extraction

The inspected model has 30 Video-DiT blocks. Normal `infer_action` encodes the
current image once, executes the Video-DiT prefill once, and caches a 3072-D K/V
for every layer; all Action-DiT refinement iterations reuse those caches.

Before labels are inspected, fix structural quintiles at layers 0,7,14,22,29.
For each selected layer, save the float32 token mean of:

- the post-block video hidden state;
- the current layer's RoPE-transformed, normalized K;
- the current layer's V.

This yields `[5,3,3072]` per state rather than full token dumps. The video branch
is normally cross-conditioned on text and proprio, so these are world/visual
branch representations, not purely visual embeddings.

The optional feature return defaults to disabled. When enabled, a separate
compiled prefill entrypoint returns observational pooled reductions alongside
the same K/V tensors used by Action-DiT. Every feature extraction also completes
ordinary cold NFE10 inference with the saved observation, proprio and Gaussian
noise. It aborts if its action differs from the saved normal NFE10 action by more
than .001 RMSE; actual replay error is retained. The first `libero_10` and first
`libero_spatial` state form an in-process preflight gate before the remaining
states. No simulator is constructed or stepped.

## Signals and analysis

For every consecutive pair, compute cosine distance and relative L2 for all 15
layer/representation vectors. Cheap baselines are normalized-proprio cosine and
relative L2, raw-state relative L2, raw two-finger gripper L2 plus an exploratory
.005 change indicator, and raw-pixel RMSE/MAE for both cameras together and each
camera separately. No separate vision model is used.

For each label threshold report all predeclared signals, global Spearman rho,
within-task rho direction, suite correlations, task-macro rho with a 10,000-draw
task bootstrap, and untrained AUROC for N*>=6. Benjamini-Hochberg correction is
applied across the complete signal family within each tolerance.

For Video-DiT signals also report descriptive partial Spearman after rank
residualization on task fixed effects and three predeclared cheap controls:
normalized-proprio relative L2, raw gripper L2, and combined raw-pixel RMSE. This
does not fit or cross-validate a selector and cannot establish causal incremental
information.

Interpretation must account for temporal correlation, multiple inspected layers,
one checkpoint/noise realization, mean-pooling blind spots, and N* being distance
to policy NFE10 rather than task correctness or closed-loop success.
