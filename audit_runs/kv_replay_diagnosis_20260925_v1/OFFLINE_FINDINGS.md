# Exact-replay failure: offline findings and diagnostic readiness

## Current finding

The cause of the failed 2026-09-25 recovery is **not yet proven**. Different
action/future Gaussian seeds are excluded by the code and passed runtime input
checks. Configuration, checkpoint/source hashes, framework/CUDA versions and
reported GPU model match; output directories differ. No mismatched action or KV
tensor was retained by the failed process, so its actual error cannot be
reconstructed or assigned to a particular kernel offline.

The strongest existing lead is cross-compilation/runtime numerical
reproducibility. It is supported by an independently rechecked earlier example,
not by a claim that every compiled call is nondeterministic.

## Historical raw-tensor precedent, verified again

Original tensors from the September 24 one-pass audit and diagnostic were
hash-checked and compared directly by `check_existing.py`. These are a DIFFERENT
state/run from the current failure: task0/episode0/plan0, not failed plan1.

| Comparison in the earlier experiment | Action result | Current KV result |
|---|---|---|
| Repeated joint call, same compiled process | Exact | All 30 layers exact |
| Future seed72 versus seed71, same process | Exact | All 30 layers exact |
| New joint run versus saved historical joint | RMSE 0.0020744298276423145; max abs 0.015625; 102/224 elements differ | First difference at zero-based layer1 |
| New current-only versus historical current-only | Exact | Not re-evaluated in this focused check |

Cross-run context, context mask, observation latent, initial action noise/flow
state, timesteps, deltas and future noise are all exactly equal in that earlier
comparison. Full layer comparisons and source tensor hashes are retained in
`EXISTING_EVIDENCE.json`. The existing September 24 diagnostic also found that
an independent precision-cast intervention changed results; that intervention
is NOT being applied to this production audit.

## Static localization for the current failure

- Production `infer_action` creates a local seed42 generator on every call;
  future noise uses independent CPU generators. Neither inherits a consumed
  global RNG stream from earlier states.
- The action schedule builder is functional, and its Euler step is
  `sample + model_output * delta`; there is no scheduler step-index state to
  advance across candidates or observations.
- Production clones compiled prefill outputs and exported caches. This is
  evidence of intended buffer ownership, not a runtime proof that every compiled
  reuse case is correct.
- The old extraction processed state0 seeds71–74 before state1. Recovery entered
  state1 directly after the same three state0 warmups. Logical call order is an
  observable difference; its causal significance must be tested.
- Each job used a different worker-local Inductor cache directory. The old
  extraction's compiled code was not archived, so that exact graph cannot be
  inspected retrospectively from the retained extraction artifacts.

## Prepared diagnostic and verification

See `DIAGNOSIS_PLAN.md`. Only two frozen observations; four fresh-process cases
on one sequential GPU allocation (two logical orders, two repeats/order).
The old-KV action intervention is gated by a faithful new-KV replay control.
The diagnostic never merges tensors into the specificity audit and never relaxes
the original exact-replay criterion.

- Nine CPU unit tests passed: exact/changed/nonfinite/shape errors, first divergent
  KV layer, storage ownership, order/cost accounting, step-wrapper fidelity and
  restoration after exceptions.
- Frozen preflight passed: source, previous harness, input records, original
  tensors, resolved reference config and runtime hashes.
- Python compilation and shell syntax checks passed. Full GPU execution is
  **unrun**; these CPU tests do not prove GPU diagnostic fidelity.
- Frozen harness content SHA256:
  `5a93a7ae5ec90096bd0fd049cdf0149ce57b0d7ece6e312ef99b50388b6c9970`.
- Frozen manifest file SHA256:
  `0ddbc4f31f92665dab28a55c21cdc386948e032799dcdf28c247a6e2e02fd80c`.

No production source, failed snapshot, threshold, or original audit artifact was
modified. No new GPU job has been submitted. The cluster-operations workflow
requires explicit authorization for the exact target in `AUTHORIZATION_REQUEST.md`.
