# Joint-path behavioral sanity and one-pass timing

Status: E16 and exact-target GPU submission authorized on 2026-09-25.
No behavioral PASS/FAIL is available before collection completes.

## Objective

Compare released current-only Fast-WAM with joint `[current, noise1, noise2]`
Video-DiT prefill, while Action-DiT reads only the current KV slice. Determine
whether behavior is approximately preserved. Reuse valid matched C_A/C_C timing.
Do not pursue bitwise equivalence, an offending kernel, a precision-cast fix,
old probe reruns, or future-KV usefulness in this stage.

User handoff:
`/data/codex-persistent/home/attachments/48f7fa73-e638-4364-9084-a1e622e3d491/pasted-text-1.txt`.

## Matched rollout protocol

- Both methods receive new closed-loop evaluations, 36 episodes each (72 total).
  Historical SR is context only, not the primary comparator.
- Four suites: LIBERO-Long (`libero_10`), Goal, Object, Spatial; task IDs 0/1/2;
  exact historical initial states 0/1/2. Use `MATCHED_INPUTS.json`; do not select
  successful states or replace failures. Abort/incomplete is not a task failure.
- Same released checkpoint, stats, prompt, preprocessing, camera resolution,
  simulator configuration, action conversion and termination rules for both.
- H32, proper Action N10, start sigma 1, shift 5, action seed 42, CPU action RNG,
  BF16 compiled, first-frame-causal attention, no action ensemble, binarized
  gripper, 30 settling steps. E16 for both, explicitly selected by the user.
- Preserve production compiler numerics. Assert `emulate_precision_casts=False`.
  Use the verified frozen one-pass source, without changing model internals.
- Joint future noise uses independent local CPU Gaussian RNG seed 71,
  shape `[1,48,2,14,28]`, not the global/action RNG. One joint prefill per plan.
  Action-DiT receives 98 current keys/values per layer, never future KV.
- Warm up outside scored episodes. Use isolated processes/compiler caches for
  methods to avoid interleaving baseline and joint changing compile histories.
  Check structure without returning all model intermediate tensors.
- Persist every episode and its plans, normalized actions, exact initial state,
  success/termination status, source identity, and per-plan structural counters.
  Compare first-plan input identity and action RMSE across all 36 episode pairs;
  do not compare later divergent states as if they were identical inputs.
- Save complete task failure episodes. No retries to obtain success. Partial
  records remain partial; no final result unless both methods have all 36 keys.

## Predeclared operational sanity criterion

Freeze before GPU results: absolute SR difference at most 1/36 (2.78 percentage
points), and at most 2/36 outcome-discordant episode pairs. Both must hold, along
with complete matched coverage and structural checks. Otherwise behavioral FAIL.
This is a small-sample practical sanity screen, not statistical equivalence.
The cutoffs make “basically consistent” and “few disagreements” explicit; they
are a proposed interpretation, not a threshold stated by the user.

Missing/incomplete execution is NOT TESTED, not PASS or FAIL. Historical strict
KV/action acceptance failures are not silently reclassified; behavioral sanity
is a separate test with a different purpose.

## Timing reuse

`TIMING_REUSED.json` recomputes raw matched samples from `pt-gqpwf843`:
same actual H100, BF16 compiled, released checkpoint, resolution, 98 versus 294
tokens. Four frozen states × 30 alternating pairs = 120 samples/path, five warmup
pairs/state, CUDA synchronization before/after measurements, no measured
recompilation. Both C_A and C_C come from the same worker and timing scope.

Scope: prepared transformer prefill core only, which constructs the KV. Excludes
VAE/text, preparation, copies/export, video head and Action-DiT. Report means,
C_C/C_A, and `(C_C-C_A)/C_A`; do not call this whole-policy latency or speedup.

The earlier E12 extra-probe benchmark used an eager helper, transfers and different
scope. Its 30.87 ms future-Video component is contextual only, not a matched
compiled three-slot comparator. Do not use it to claim a speedup or rerun it.

## Final English Markdown report

1. Overall, per-suite and per-task SR for baseline and joint (successes/denominator).
2. Both-success, baseline-only, joint-only, both-fail counts; list discordant keys.
3. Matched first-planning-state normalized action RMSE distribution (mean, median,
   p90, p95, maximum), verified input identity; distinguish any old four-state data.
4. C_A/C_C table and relative overhead, with reused artifact provenance/scope.
5. Policy sanity PASS/FAIL under the frozen practical criterion; recommendation
   YES only if behavior and structural checks pass, otherwise NO. This is a
   recommendation for the next KV_future1 versus KV_curr(t+16) study, not evidence
   that those representations are already useful or permission to launch it.

## Authorized resource target

- Named SCO profile `loop`, workspace `share-space-01e`.
- Display name `fastwam-joint-sanity-0925-v1`.
- Pool `computing-cluster-01e` (display `computing_cluster_01e`).
- One worker, spec `N6lS.Iu.I10.1`, one GPU, 22 CPUs, 230 GiB; verify actual H100.
- SPOT / NORMAL; zero automatic retries; finite 3-hour execution cap.
- Image `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS volume `01995896-d54c-7816-90b3-0ce73bce9936`:
  `/L202500128` → `/data`, `/share-folder` → `/share`, both PV_AFS.
- Planned output `/data/ckpt/FastWAM/audits/20260925_joint_policy_sanity_v1`.
- Frozen source reuse:
  `../one_pass_future_kv_20260924_v1/source_v1`, SHA256
  `ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
- Rollout harness/launcher must pass CPU tests and be frozen before submission.
  Resource state and installed create schema must be rechecked then.

The loop-cluster-operations skill requires exact-target authorization before
creating this resource. See AUTHORIZATION.md for this job's separate approval.
