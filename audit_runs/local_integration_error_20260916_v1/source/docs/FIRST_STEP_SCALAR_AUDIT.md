# First-step training-free scalar audit protocol

This audit reuses the unchanged 295 Experiment-C states and N* labels. The primary target is `delta=.01`; `.005` and `.02` are sensitivity checks. It does not construct an environment or rerun the oracle.

## Zero-extra-NFE capture

No Fast-WAM model or scheduler source file is changed. An audit-only callable mirrors the normal first-feature denoiser's operations and is executed with the same `torch.compile(..., mode="reduce-overhead", fullgraph=True)` settings during the NFE10 sampler's first sigma=1 Action-DiT call. In addition to the normal per-layer means, it returns only structural layers 0, 7, 14, 22 and 29; the wrapper immediately computes RMS and token-dispersion summaries and releases those transient tensors. Thus the replay still performs exactly 10 Action-DiT calls, and full hidden tokens are never written to disk or retained in the artifact. The strict replay gate verifies that exposing those observational tensors does not alter the policy output beyond the existing tolerance.

The clean-action estimate follows the released flow implementation rather than an assumed sign:

```text
training_target = noise - clean
scheduler.step(model_output, delta, sample) = sample + model_output * delta
clean_hat_from_sigma = scheduler.step(velocity, -sigma, x_sigma)
```

At sigma 1 this yields `clean_hat = noise - velocity`. All trajectory statistics use normalized action space. Arm means the first six continuous dimensions and gripper is the seventh dimension.

## Predeclared candidates

Exactly 24 scalar candidates are evaluated without fitting:

- velocity: overall RMS, standard deviation, maximum absolute value, mean absolute value and temporal-difference RMS;
- first clean action: first- and second-difference RMS for all dimensions, arm and gripper separately, plus overall RMS;
- hidden tensors: RMS and mean tokenwise standard deviation for each of five structural layers;
- within-forward depth: summed adjacent-layer cosine distance and relative L2 over mean-pooled hidden vectors.

No learned projection, predictor, score combination, threshold or N allocation rule is used.

## Analysis

For every scalar and each tolerance, report signed global Spearman, per-task Spearman, finite-task macro Spearman, same-sign task count and a 10,000-draw task bootstrap interval. Primary rankings use absolute global Spearman at `delta=.01` because direction was unknown in advance.

For the top five primary scores, report task and suite correlations and easy/medium/hard distributions. For all candidates, report raw and global-direction-aligned AUROC for `N*>=6` and `N*>=8`. The previous first-hidden ridge result, rho `0.676418`, is included only as a frozen reference.
