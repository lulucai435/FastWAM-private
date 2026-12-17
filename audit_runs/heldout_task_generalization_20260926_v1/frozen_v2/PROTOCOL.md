# Strict held-out task generalization audit

## Locked scope

Evaluate task IDs3–9 of libero_10, libero_goal, libero_object and libero_spatial,
using benchmark task_order_index=0 and initial-state indices0/1/2: exactly 28
tasks / 84 episodes. Task IDs0–2 of these four suites are the development cohort
and are excluded. Keep failed episodes, do not resample successes or replace
difficult tasks. Tasks are held out from signal/feature selection, not necessarily
from checkpoint training; do not claim unseen-task policy training generalization.

Freeze layer19 (zero-based), V, relative L2, positive distance = larger tail error.
Use the same four fixed future-noise seeds71–74 as development, averaging the
four scalar distances, not the tensors. No layer/K–V/metric/sign/seed selection,
threshold optimization, classifier, or post-result protocol changes.

## Comparable collection and signal extraction

Use the exact frozen original E16 development collection source and its released
checkpoint/preprocessing: H32, proper N10, E16, shift5, BF16 compiled, action
seed42, CPU Gaussian generation, wait30, original gripper processing, no action
ensembler. Preserve original suite episode limits (libero_10:700 action steps;
others:400). Only the task file and output location differ from full development
collection; three initial states per task remain fixed.

The original collection recorder includes four observational video probes; retain
that code unchanged, but do not analyze those extra latent residual candidates.
The executed policy remains the original current-only policy, as in development.
After freezing the new observations/actions, replay the same production joint
three-slot first-frame-causal path used for the selected signal. Future slot1 is
at sigma1, not a newly denoised video prediction. Save only the prespecified
layer19 V tensors, losslessly, for current and each future seed. No search outputs.

Use current seed71 as the next-realized target and four future distances as in
development. Record within-process seed invariance; keep structural causality,
input provenance and finite-value checks. Do not require replay action equality
against the collection policy, and never replace executed actions with replayed
actions when constructing labels. No old development-state overlap replay gate.

## Labels and metrics

Copy the original label function unchanged: K4 = RMSE(old[16:20], new[:4]);
full16 = RMSE(old[16:32], new[:16]), all seven normalized action dimensions.
Strict reliable threshold remains K4 < 0.1. Terminal partial chunks are retained
but have no subsequent transition; never fabricate pairs across episode borders.

Primary: pooled K4 rho, raw task-demeaned K4 rho, pooled full16 rho, raw
task-demeaned full16 rho; all28 per-task rhos, positive/negative/zero/undefined
counts, positive fraction using all28 tasks and separately defined tasks,
per-task median/Q1/Q3 over defined rhos. Explicitly retain tasks with no usable
transitions as undefined. Secondary AUROC/AP only when both classes exist;
report class counts and do not tune threshold/sign to improve them.

Compare with the original 12-task/36-episode development cohort using identical
four-seed aggregation and metric definitions. Report transition and episode
counts, successes/failures, and the full per-task table with task descriptions.
No pooled replacement for the per-task generalization assessment.

Verdict is a descriptive scientific review, not a tuned cutoff or a significance
test: PASS requires coherent positive pooled/within-task evidence for both labels
and broadly consistent task-level direction; PARTIAL denotes mixed/attenuated or
task-dependent evidence; FAIL denotes little, absent or reversed generalization.
Publish actual effect sizes and exceptions. Do not claim causality, online
availability at t (the signal uses realized current(t+16)), or deployment safety.

## Execution and completion

Prepare one finite 01e single-GPU SPOT job, four-hour timeout plus30s grace,
zero automatic retries, both /data and /share mounts. Obtain fresh resource
authorization before submission. Use separate collection and feature processes
so their pinned source trees cannot cross-contaminate imports. Record actual
completed counts, source/checkpoint/initial-state hashes and stage return codes.

The objective is not complete until all84 episodes are accounted for, all28 tasks
are represented (including undefined metrics), raw labels and fixed distances
are verified, statistics are independently checked, and an English markdown
report contains overall statistics, the per-task table, sign fractions,
development comparison and Task-general signal: PASS / PARTIAL / FAIL.
