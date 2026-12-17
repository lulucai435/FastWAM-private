# Historical preparation and submission notes — superseded by STATUS.md

User confirmed proceeding with the recommended shift5 schedule and authorized
submission. Job `pt-6s9idvd9` was created once with display name
`fastwam-prior-compute-0927-v1`; its post-submit state was `STARTING`.
Resolved configuration verifies `computing-cluster-01e`, one worker/one GPU,
SPOT/NORMAL, zero retries and both `/data` and `/share` AFS mounts.
The frozen package is `frozen_v1`; its 34 tests, source imports, saved config and
shell syntax passed. `FROZEN_RECORD.json`, `SUBMISSION.md`, `JOB_SUBMITTED.json`
and `FROZEN_CPU_TESTS.log` record the attempt. No environment rerun is performed.
No measured prior-guided result or scientific verdict is claimed yet.

The lightweight monitor `/root/monitor_prior_compute_v1` watches this job only;
it cannot restart, resubmit or stop it. The worker has a six-hour timeout.

## Completed preparation

- Inventoried all 772 prior-bearing planning states from the verified held-out
  cohort: 28 tasks / 84 episodes, including failed episodes. `INPUTS.json` pins
  the original files, adjacent-state pairing, previous normalized action tail,
  shared seed42 Gaussian noise convention and existing fixed signal values.
- Verified all original state-file hashes, current/previous image continuity,
  16-step spacing and exact archived initial noise. No feature re-extraction
  or signal reselection is needed.
- `ANALYSIS_PLAN.json` fixes primary delta0.01, secondary0.005/0.02/0.04,
  conservative suffix oracle, pooled signal-only quintile edges, non-monotonicity
  definitions, and the planned55 Action-DiT calls per state (42,460 measured total).
- Thirty-four CPU tests passed: masked initialization for every N, unscaled last16
  noise, fresh N10, first-hit versus suffix oracle, strict threshold/fallback,
  first16-only RMSE, tied-score bins, non-monotonicity, and oracle comparison
  with independent nested loops.
- Implemented the schedule-independent statistics and English draft renderer in
  `analyze_compute.py`. Tests cover pooled versus task-demeaned correlations,
  tied ranks, undefined constant-label correlations, all four thresholds,
  same-signal-range task heterogeneity, empty bins, duplicate-state rejection,
  frozen bin boundaries and complete raw error-curve CSV exports. These are
  synthetic tests, not measured scientific results.
- Created `source_working` from the pinned one-pass feature source. Added only
  the opt-in `action_prior_mask` argument to `infer_action`. Tests execute the
  actual initialization AST block for all N, comparing against the independent
  NumPy definition, including exact unscaled tail noise and unchanged default
  behavior. All 174 parent-manifest files were checked; only `fastwam.py` differs.
  The working copy is NOT frozen and has no submission manifest yet.
- `sweep.py` now executes ten independent candidates with an explicit required
  schedule choice, shared seed42 noise/conditioning and the original fresh N10
  branch. A temporary wrapper outside the actual denoise callable counts calls
  and records first network inputs and every timestep. It checks these against
  initialization, actual dtype, schedule constructor and sampling metadata.
  It is restored on success/failure. No additional network evaluation is made.
- CPU tests execute the actual model initialization and sampler loop AST with a
  synthetic denoiser. They observe separate N1..10 runs and 55 calls, and reject
  whole-chunk prior mixing, wrong first inputs, a hidden extra forward, wrong
  timesteps/schedule, changed conditioning and wrong noise. Both candidate
  schedule options were tested without making a scientific schedule decision.
  `SYNTHETIC_CPU_TRACE.json` records these synthetic tests, not LIBERO results.
- Added `collect_compute.py`: original image/proprio preprocessing, checkpoint
  and source checks, three N10 warmups and a complete 772-state offline sweep.
  Added durable per-state arrays/trace markers in `artifacts.py`, and a standalone
  `review_compute.py` that rereads all actions, recomputes errors and exports the
  fixed analysis. A synthetic three-state integration test covers that entire
  save/read/review/export path (provenance is mocked only in this CPU test).
- Added `run_compute.sh` with a finite six-hour timeout, host-driver library
  precedence, required `/share` access, worker-local compiler caches and strict
  no-overwrite behavior. A confirmed schedule and frozen source/harness hashes
  are required before CUDA initialization. No runnable confirmed plan exists.
- CPU artifact tests reject corrupted arrays, identities, schedules, call counts
  and incomplete state sets. The real first archived state loads two 256x256x3
  images, 1x8 proprio, 32x7 previous action and 32x7 epsilon; its saved config
  resolves outside Hydra with video_size=[224,448]. No model weights were loaded.
- Both CLI help/import checks and shell syntax validation passed. The source is
  still a working copy; full compiled GPU execution is not yet verified.

## Implementation finding

The parent `infer_action(action_prior, start_sigma)` mixes all32 positions.
Zero-filling positions16:32 would produce u*epsilon there and violate the new
request. The new opt-in positional bool mask uses `torch.where` to leave those
positions as epsilon. N10 can use the original no-prior branch. The original
model source and prior audit snapshots have not been modified. CPU tests do not
verify compiled execution, CUDA precision or learned model predictions.

## Schedule decision — now confirmed

The handoff fixed initialization and N steps but not timestep spacing.
After the clarification question, the user authorized proceeding with:
actual start_sigma=N/10, keep the released shift5 constructor, finish at sigma0.
This preserves the existing fresh N10 baseline schedule. Independent CPU traces
of the actual scheduler produced the following ideal (float32-rounded) nodes:

- N2: 0.2, 0.108695656, 0.
- N4: 0.4, 0.326086968, 0.238095254, 0.131578952, 0.
- N10: 1, 0.978260875, 0.952381015, 0.921052635, 0.882352889,
  0.833333313, 0.769230783, 0.681818187, 0.555555582, 0.357142866, 0.

These are not uniform0.1 sigma increments. Choosing a linear sigma grid would
also change the N10 schedule. The approved choice is shift5, not linear sigma.

## Remaining work

Monitor the single authorized offline sweep; independently verify actual
counts, all action/error curves and oracle labels; publish the English report
with Single-scalar compute allocation: PROMISING / PARTIAL / WEAK.

The approved resource plan is in `SUBMISSION.md`; the earlier draft is retained
as history. This submission uses the new user authorization, not a prior task's.

## Historical decision blocker audit — resolved by user authorization

Preparation is complete to the point allowed without selecting the scientific
schedule or creating new GPU resources. The last three consecutive goal turns
each identified the same unanswered schedule decision and missing new-attempt
authorization while completing the remaining safe CPU implementation work.
The latest audit reread the user objective, completion checklist, resource plan
and test log: 34 tests pass, but there is no confirmed RUN_PLAN.json, submitted
job record or measured result. Automatic goal continuations are not consent.

The earlier decision blocker was resolved when the user said
“OK,我知道了,可以提交，授权”. Shift5 was then frozen and the authorized single-GPU
SPOT attempt submitted. The research objective remains incomplete until the
measured sweep and scientific review finish.

No scientific conclusion can be drawn from CPU tests. No prior-guided measured
error curves, N* labels, correlations or final verdict exist yet.
