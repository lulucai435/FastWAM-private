# Closed-loop previous-action refinement audit

Active request:
`/data/codex-persistent/home/attachments/acb6cb4b-6cb3-498e-8811-e8ea6fa81cd2/pasted-text-1.txt`.
This supersedes the earlier `be099da1-8094-4b49-8b4c-c8ca4b8421d3` request.

Exactly three new policies, each 12 tasks × initial states 0/1/2 = 36 full
closed-loop episodes, until ordinary success or the unchanged suite step limit.
Baseline Full N10 is historical data only: 35/36, 558 plans, H32, E10.

| Method | Bootstrap | Subsequent sampler | Normalized prior |
| --- | --- | --- | --- |
| Cold N2 | Full N10, sigma1 | Proper N2 from sigma1 to0 | None |
| Zero-prior N2 | Full N10, sigma1 | Proper N2 from sigma0.75 to0 | All zeros |
| Previous-prior N2 | Full N10, sigma1 | Proper N2 from sigma0.75 to0 | Own previous output[10:32], then ten zero rows |

Released checkpoint/preprocessing/gripper behavior, seed42 CPU-local Gaussian
RNG, shift5, H32, E10, no ensemble remain unchanged. No future probe, R_t,
future RGB decode, adaptive N/sigma, additional sigma sweep or training.
Prior reuse occurs in normalized space before action execution conversion.
Exactly one normal observation prefill per planning call; no cached observation
features carried between control states.

The continuous scheduler constructs each N2 grid independently, not as an N10
prefix. Ideal sigma nodes are [1, 5/6, 0] and [0.75, 15/28, 0]. Preserve the
released BF16 schedule casting and explicitly log quantized timesteps/deltas;
their tiny rounding residual must not be described as a new sigma policy.

## Timing and baseline denominator

The updated request requires actual synchronized total planning/model time over
36 episodes, with N10 bootstrap included, model loading/compile/warm-up and
environment stepping excluded. N2 steady-state and Action-DiT wall-clock are
reported separately. NFE totals are not used as a surrogate for speedup.

The old 36-episode baseline **does not have a logged clean total model time**.
83.87 ms is an independently measured steady-state mean from four frozen states.
`558 × 83.87 ms` is an estimate, not an actual historical total. The user has now
authorized offline inference-only replay of all 558 old saved baseline inputs,
without environment rerun or teacher queries on new policy states. The replay
uses the same original prediction function and synchronized timing hooks as the
new methods, after warm-up and before any new environment is created. Saved
axis-angle proprioception is converted back to a simulator-format quaternion;
all 558 inputs pass bitwise float32 state round-trip checks. The original image
and proprioception preprocessing and execution-action conversion remain inside
the timer. Loading inputs, reconstruction, validation and serialization are
outside the timer, as are loading, compilation, warm-up and environment stepping.
The report labels this as a newly measured offline-replay denominator, not
recovered historical timestamps. Each replayed output must match its recorded
N10 output within RMSE 0.001, with identical noise, initial flow and schedule.

## Preparation status

`experiments/libero/previous_action_refinement.py` implements the fixed policy
state and numerical sampler checks. `tests/test_previous_action_refinement.py`:
47 combined policy/runner/analysis/scheduler CPU tests passed, including real tiny DiT modules, exact 10+2+2 Action-NFE,
unchanged RNG, prior ownership, alignment, zero padding and invalid-cadence
rejection, actual executed-prefix tracing, episode reset, matched episode
aggregation, bootstrap accounting and invalid output rejection. The runner reuses
the frozen evaluator's complete episode loop and its actual max-step limits:
400 for spatial/object/goal and 700 for libero_10. These are not released-checkpoint
GPU or closed-loop results. Test log: `cpu_tests.xml`.

Runner: `experiments/libero/run_previous_action_refinement.py`. It warms compiled
kernels on a staged frozen observation before evaluated episodes and records
these calls separately; no warm-up actions enter control or provide episode
priors. Each evaluated episode resets the policy and obtains its own N10
bootstrap. Numerical validation/serialization run outside inference timers.
Action-range wall-clock uses synchronization before the first and after the
last Action forward; this adds two synchronization boundaries to complete-plan
timing and is disclosed rather than treated as uninstrumented timing.
All inference/timing wrappers are installed before frozen-input warm-up and remain
installed through all episodes. Each evaluated plan records the Dynamo compiled
graph-count delta; a nonzero delta fails before action execution, so compilation
cannot silently inflate the reported bootstrap/steady-state model time. Two new
CPU checks cover warm-up passthrough and contaminated-timing rejection. Actual
released-GPU compilation behavior remains a runtime gate, not a CPU-test claim.

Analyzer: `experiments/libero/analyze_previous_action_refinement.py`. It requires
all 108 complete episodes, validates all priors/schedules/executed prefixes,
and reports per-suite/per-task success, paired zero-vs-previous outcomes,
measured total inference seconds and N2 latency. It requires all 558 unique old
baseline replay states and uses their measured total as the speedup denominator.
Duplicate replay states, changed outputs, invalid schedules, compilation inside
timers, mismatched file hashes and any environment execution in replay fail
verification. New-method totals include all 36 Full-N10 bootstrap calls.

The user authorized the exact target in `PLANNED_SUBMISSION.json`: original pool,
one SPOT GPU, four-hour upper execution limit, no automatic retries, including
the old-input-only offline timing replay. See `AUTHORIZATION.md`. The immutable
harness includes all 558 observation archives and verifies their hashes before
model loading. Submission identity and live state are recorded separately after
creation; this preparation document alone is not evidence of GPU execution.
