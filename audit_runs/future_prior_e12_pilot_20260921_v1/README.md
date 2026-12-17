# C0 E12 Pilot: Completed and Reviewed

This is a new E12 observational experiment, not a continuation of dynamic-N.
The full objective remains all 36 fixed episodes plus independent result review.
Pilot `pt-331r10iv` was submitted on 2026-09-21 at 14:08:35 +08:00.
It succeeded at 14:20:44 +08:00 after 9m44s of job runtime, with zero retries.
The released-weight decoder gate and independent raw-data/statistical recheck passed.
One successful episode produced 25 transitions, including only three stale labels.
The primary R12 AUROCs are 0.484848 (RGB) and 0.500000 (frozen VAE features):
this pilot does not establish a stable useful reliability signal.
See the [reviewed English results](RESULTS.md), [recheck evidence](RESULT_RECHECK.json),
[submission.json](submission.json), and [authorization](AUTHORIZATION.md).

- [Original request](../../docs/FUTURE_PRIOR_E12_C0_REQUEST.md)
- [Fixed protocol and evidence gates](../../docs/FUTURE_PRIOR_E12_C0_PROTOCOL.md)
- [Exact proposed pilot target](PLANNED_SUBMISSION.json)
- Submitted frozen source: `source_v2/`, SHA256 `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`, 213 files.
- The original `source/` preparation is retained unchanged. V2 adds only the
  float resize-boundary clamp and regression test/documentation. Its tests:
  78 passed, 1 optional historical-snapshot fixture skipped, zero failures.

## Preparation evidence

The model/preprocessing/probe files match the reviewed E16 source. The only
evaluator change passes the execution interval to the observational recorder.
Probe collection arithmetic, hooks, and RNG checks are unchanged. The full
v2 GPU evidence gate passed against the old frozen E16 source; this does not
establish the NEW decoder indexing on released weights. The completed pilot now
provides that new runtime evidence; see RESULTS.md.

CPU tests cover both E16 regression and E12 opt-in, unchanged execution in the
actual rollout-loop AST with synthetic environment/model inputs, endpoint and
frame-cadence rejection, real tiny-architecture causal decoder indexing/reset,
single-frame feature symmetry, labels, scalar averaging, actual wrong-future
distances, fixed phase commands, rejection of incomplete pilot markers, and
synthetic raw-record-to-analysis artifacts. Synthetic tests are not scientific
or released-model evidence.

## Follow-up status

The formal 36-episode run has subsequently completed and passed independent
review. See the [full C0 report](../future_prior_e12_full_20260921_v1/RESULTS.md).
The numbered list below records the original pilot-to-full workflow.

1. Pilot approval and submission are complete: one SPOT GPU, one episode,
   one-hour cap, zero automatic retries, unique output root.
2. Pilot runtime inventory, decoder indexing, real collection, residual/feature
   generation, controls, all 12 plots, and independent review are now complete.
3. Separate authorization and execution of the fixed 36-episode full dataset
   using the same passed source. No failures are replaced; pilot is not pooled.
4. Full raw-data/statistical/causal recheck, matched E12 SR, visual plot review,
   and the final English report with all requested deliverables.

The `loop-cluster-operations` submission-authorization gate prevents launching
billable work before exact-target approval. No classifier, action intervention,
adaptive prior/sigma/N, or speedup claim is included.
