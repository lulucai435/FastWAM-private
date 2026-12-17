# Future-KV reliability audit status

Job **pt-c4qgw3xw SUCCEEDED** at 2026-09-25 15:41:43 +08:00, with zero retries.
All 408 states, 1,860 KV bundles and 372-transition statistics are present.
The full independent tensor/statistical recheck PASSED. The English report,
all-layer appendix and original-label table are finalized and reviewed:
[RESULTS.md](RESULTS.md), [ALL_LAYERS.md](ALL_LAYERS.md),
[TRANSITIONS.csv](TRANSITIONS.csv). The requested audit is complete.

Main result: layer19/V/relative_l2 (zero-based), mean4 K4 rho=0.600929,
task-demeaned rho=0.537748, AUROC=0.876791, reliable AP=0.964568.
Positive task correlations: 11/12. Four seeds all select the same winner;
AUROC ranges 0.873798–0.878197. Averaging improves ranking stability slightly
but does not clearly improve predictive performance. These are in-sample,
observational results, not a validated deployment gate or old-tail safety claim.
See [AUTHORIZATION.md](AUTHORIZATION.md) and [SUBMISSION_RESULT.json](SUBMISSION_RESULT.json).
BLOCKED_AUDIT.md is retained as a historical record, not the current state.

Submitted at 2026-09-25 14:58:49 +08:00. Immediate describe/get-workers checks
show INIT / Pending. Approved owner, pool, one worker/GPU, SPOT/NORMAL, exact
image/frozen command, both typed PV_AFS mounts and zero retries were verified;
see [SUBMISSION_VERIFIED.json](SUBMISSION_VERIFIED.json) for the historical
submission snapshot. Actual H100 80GB HBM3, torch2.7.1+cu128/CUDA12.8 and the
production BF16 compiled path are now verified from runtime.json and logs.
The low-cost monitoring agent finished; the parent is collecting and reviewing.

## Verified preparation

- Historical E16 cohort: all 36 episode records and 408 planning-state archives
  verified against the original manifest; all 372 transitions are adjacent within
  episodes, exactly 16 controls apart, with identical endpoint camera frames.
- Recomputed original float32 K4/full16 labels match the four-seed historical
  table exactly: 298 reliable, 74 stale. Failed episodes are retained.
- Planning-image preprocessing functions are AST-identical between the historical
  collection source and the proposed production joint source.
- Input manifest SHA256:
  `f03ba5091ab305f18ab080a4aaf7aec7d64d828839039708c0d8dcd41720ad96`.
- Production snapshot: 174 files checked against content SHA256
  `ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
- Frozen harness **frozen_v2**, content SHA256
  `cd3b91a9e44b94c41fb442f6ec57ffe6fa7248c49684d11f4e43f7deae7d137a`.
  The unsubmitted frozen_v1 is retained; v2 fixes the helper's source-path
  resolution when running tests from a snapshot subdirectory. Only v2 was
  submitted; v1 was never run on a GPU.
- 26 CPU tests cover labels, distance definitions, tied AUROC/AP, single-class
  and constant cases, task demeaning, seed averaging, full candidate coverage,
  cross-episode/missing/duplicate rejection, trace invariants and serialization.
- 19 existing frozen tiny-model tests pass; five pytest XML `record_property`
  warnings only. These are not a substitute for production GPU validation.
- Independent post-collection verifier [recheck.py](recheck.py) is prepared
  outside the frozen GPU harness. It recomputes distances from every archived
  tensor, all 900 layer/seed rows, 10,800 task rows, seed variability, disjoint
  averaging, the selected best candidate, original labels and artifact hashes.
  It uses separate ranking/pairwise AUROC/AP and distance implementations, not
  the worker's analysis functions. Its 18 CPU tests pass, including intentional
  corruption of correlations, class scores, task signs, seed grouping, winner
  selection and coverage. See `recheck_tests.xml`.
  These tests are preparation evidence. The real full-collection recheck also
  passed, separately from the synthetic tests; see COLLECTION_VERIFIED.json.

## Executed run

See [SUBMISSION_PLAN.json](SUBMISSION_PLAN.json): profile loop, workspace
share-space-01e, pool computing-cluster-01e, one N6lS.Iu.I10.1 SPOT worker,
3-hour maximum, zero retries, both /data and /share AFS mounts. Actual H100
hardware verified. Display name:
`fastwam-future-kv-reliability-0925-v1`.

Replay 408 saved states, seeds 71–74 on each nonterminal state; 1,524 measured
joint calls / 15,240 Action NFE plus three warmup calls. Save 1,860 lossless K/V
bundles (62.58 GiB tensor payload). No environment action, old extra-probe or
classifier training. Unique output:
`/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1`.

## Completion evidence

Every saved KV bundle was independently hashed/read and every distance was
recomputed from the BF16 tensors. Original K4/full16 labels, frame endpoints,
900 aggregate/seed rows, 10,800 task rows, seed stability and winner selection
were independently checked. COLLECTION_VERIFIED.json records numeric checks;
COMPLETION_AUDIT.json binds the reviewed English report and requirement coverage
to the verified raw summary. Worker artifacts were not modified.

The final report answers the main association and noise-stability questions,
including weak/unstable early-layer counterexamples, class prevalence, task
heterogeneity and the absence of held-out/deployment validation. No classifier
training, new environment rollout or further GPU submission was performed.

Authorization was granted explicitly after the historical blocker audit.
`SUBMISSION_PLAN.json` now records `authorized=true`. No resubmission is needed.

See [PROTOCOL.md](PROTOCOL.md) for exact conventions, limitations and gates.
