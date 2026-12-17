# Offline Video-KV reuse audit — preparation

Status: interpretation confirmed; runner and analysis prepared for a finite GPU
job. No GPU job submitted and no new environment episode run. The original objective is the attachment
`b61d315b-7046-43de-b1d2-1a198dee2992/pasted-text-1.txt`.

## Scope and verified data

Use the historical Full-N10 E10 matched trajectories, not new N1 trajectories.
The immutable replay catalog is
`../previous_action_refinement_20260922_v1/frozen_v1/BASELINE_REPLAY_INPUTS.json`.
Its SHA256 is `1204963f494864a1b50cacea65d2ce0145de56e3d9a9e1245d6e568d9e433b6b`.
It points to the saved preprocessed camera images, normalized proprioception and
historical actions. Observation files and original episode records were verified
against their pinned hashes before constructing transitions.

There are exactly 12 tasks, 36 episodes, 558 plans and 522 consecutive E10
transitions. Pair only adjacent plans within the same episode; check the actual
environment-step difference is ten. Keep the failed `libero_10/task1/episode2`
episode and all its 69 transitions. IDs are zero-based.

Exactly two fixed action samplers: Full N10 at sigma 1 and Zero N1 at sigma 0.5.
H32, current proprio/text, CPU-local seed42 action noise and shift5 are unchanged.
There is no previous-action prior, adaptive controller, predictor, deployment
threshold selection, environment execution, future Video-DiT probe or RGB decode.

## Confirmed interpretation and limitation

The released model appends proprio to the text context before preparing the Video
expert. Its prefill applies cross-attention to that context between layers.
Consequently, genuine old Video KV is not an image-only representation: later
layers can contain old proprio and instruction information. Source locations in
the frozen `future_prior_e12_pilot_20260921_v1/source_v2` tree:

- `src/fastwam/models/wan22/fastwam.py`: `infer_action`, append proprio to context,
  pass context to `video_expert.prepare`, and call Video prefill.
- `src/fastwam/models/wan22/mot.py`: `_prefill_video_cache_tensor_core`, between-layer
  `_apply_expert_post_block_tensor` cross attention.

Proposed faithful cache-reuse interpretation: replace only the stored K/V tensors
while every explicit Action-DiT context/proprio input is freshly constructed from
the current state. Do not substitute old context/proprio tensors. A CPU real-DiT
test checks that changing proprio alone leaves first-layer KV unchanged but
changes later-layer KV, demonstrating this caveat directly.

It would be misleading to call this a pure image-only intervention. Rebuilding
old-image KV with current proprio would instead be a different counterfactual,
not a deployable reuse of the previously stored cache. Do not silently change to
that experiment. The user confirmed the intended interpretation on 2026-09-23;
see `INTERPRETATION_AUTHORIZATION.md`.

## Paired paths and controls

Each current state uses the same observation, current text/proprio, noise,
initial flow state, scheduler, timestep and masks across fresh, previous, same-KV
and unrelated-KV calls. The adapter records and compares these tensors exactly.
Reuse must make zero Video prefill compute calls, exactly one current VAE call,
and exactly the assigned Action NFE. Text encoding is invoked on every path;
no text embedding cache is introduced.

The same-KV control substitutes current fresh KV and must reproduce the fresh
action to numerical precision. The wrong-KV donor is prescribed before seeing
results: the next distinct `(suite, task)` in sorted cyclic order, episode zero,
first plan. It cannot come from the current task. Report its errors and paired
increase relative to previous KV; do not assert an outcome or choose a donor
post hoc to manufacture a large effect. Wrong-task KV also contains its donor's
implicit context, a limitation of this negative control.

## Metrics and analysis definitions

- Primary normalized-action RMSE uses the first ten actions. Also report first
  four and all 32, with mean, median, quantiles and per-task distributions.
- Latent RMS-L2, relative-L2 with denominator `||z_previous|| + 1e-12`, and cosine
  distance are computed on the current/previous observation VAE outputs.
- Oracle KV metrics concatenate K and V conceptually within each layer, reporting
  RMS-L2, relative-L2 and cosine. The aggregate uses all elements, not an
  unweighted average of normalized layer scores.
- Report pooled and per-task Spearman correlations, plus task-demeaned Spearman:
  subtract each variable's raw within-task mean first, then rank the residuals
  with average tied ranks. Group by `(suite, task)`, not by episode.
- Undefined constant-signal correlations are null with a reason, never zero.
- Relate each cheap latent signal to aggregate/layerwise oracle KV drift and
  relate KV drift to action error. Oracle KV metrics are not deployable gates.
- Report strict fractions `<0.01`, `<0.02`, `<0.05`; all are descriptive. No
  threshold optimization, gate training or independent-transition p-values.

## Timing contract

Use the same released prediction/preprocessing/action-conversion path for fresh
and reuse, with compiled kernels warmed before measurements. Retain ordinary
current text handling in both paths. Measure synchronized complete planning,
VAE encode, fresh Video prefill, cheap drift and Action generation. Reuse includes
current VAE + cheap drift + old-KV lookup + current action generation; no fresh
prefill may be hidden outside its timing for constructing Action conditioning.

Oracle KV drift, validation, host serialization and owned cache archival copies
are outside planning timers. Normal released compiled-cache cloning stays in
both paths. CUDA synchronization boundaries add instrumentation overhead; report
that rather than suggesting this is an uninstrumented production benchmark.
Reject any evaluated call that creates a new compiled graph. Fresh and reuse
measurements must use the same job/hardware, especially for Zero N1 at sigma 0.5.

## Remaining work

- Obtain authorization for the exact finite GPU target in PLANNED_SUBMISSION.json.
- Run only the authorized offline audit; verify all 522 paired transitions under
  both samplers, controls, timing and statistical outputs before completing goal.

The runner, per-record verifier, statistical aggregator and English renderer are
implemented. A synthetic full-catalog collection test checks all 522 identities,
episode resets, donor reuse and accounting. The real tiny-DiT tests exercise both
timing orders and all four KV modes; they do not replace a GPU preflight.

Main collection performs 4,176 predictions / 22,968 Action-DiT evaluations.
Thirty-six additional Zero-N1 calls construct episode-initial/donor caches;
26 warm-up calls use 134 Action evaluations. These setup/warm-up calls are
separately recorded and excluded from primary steady timing. Total planned calls
are 4,238 and total Action NFE is 23,138, with no environment action execution.
All previous caches are from their own immediate predecessor in the saved E10
trajectory, never from a prior reused-cache intervention.

The launcher enforces a 14,400-second runtime limit, unique output directory and
no automatic retry. The intended worker is one H100 80GB with the previously
verified PyTorch 2.7.1+cu128 / CUDA 12.8 environment; startup checks the actual GPU.
Warm-up happens before measurement, and each later call rejects new compilation.

The dataset and CPU mechanisms are preparation evidence, not a result of the
released-model GPU experiment. No claim about reuse safety is available yet.

## CPU progress after initial preparation

The earlier two test files reported 31 passed (36.22 seconds). The original
`cpu_tests.xml` records only the earlier nine-test run and is historical.
`CPU_VALIDATION.json` records that historical command and implementation hashes.
`final_cpu_tests.xml` records the final three-file suite for the frozen runner.

New checks cover each serialized record's current proprio/text/image/context,
noise, initial flow, timestep/delta, source-cache identity, exact inference counts,
RNG stability, absence of in-timer compilation, and same-KV numerical replay.
They reject stale explicit proprio, hidden fresh prefill, cached text, malformed
sampling, nonfinite timing and corrupt KV sufficient statistics. Raw per-layer
squared norms, squared differences and dot products allow independent CPU
reconstruction of reported KV drift without saving every large KV tensor.

The released evaluator inspects `infer_action`'s signature before compiled
inference. The wrapper now retains that signature via `functools.wraps`, with
a test checking signature equality. This fixes an integration issue found during
preparation, not a failure of a submitted GPU task.

No result-dependent wrong-KV donor selection is permitted. Tests explicitly allow
a weak or reversed wrong-KV contrast and require it to be reported rather than
discarded. Current statistics do not fit a predictor or select a deployment gate.
