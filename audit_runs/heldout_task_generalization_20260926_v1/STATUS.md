# Held-out task generalization audit — complete

## Current state

**Complete and reviewed. Task-general signal: PASS (descriptive, not universal).**
Job **pt-kmntjzlr** succeeded on September26, 2026 at22:38:35 +08:00, zero retries.
All 28 tasks / 84 episodes / 856 states / 772 transitions were included. Full
post-run CPU review checked every original label and saved feature bundle, all
seed distances, independent pooled/per-task statistics, quartiles and tables.

Final English report: **RESULTS.md**. Verification: `REVIEW_COMPLETE.json` and
`COMPLETION_AUDIT.md`. K4 pooled/demeaned rho:0.486619/0.434170; full16:
0.554390/0.540881. K4 is positive in26/28 tasks; full16 in24/28. Exceptions and
limitations are explicit in the report. 3172 measured calls plus3 warmups used
31750 Action-DiT evaluations, with no environment rerun or training in v2.

All prior submission/authorization/failure sections below are historical. No
new authorization, retry or resource action is needed for this completed audit.

## Historical v2 submission

Following explicit user authorization, one offline recovery job was submitted:
**pt-kmntjzlr**, display name `fastwam-heldout-task-replay-0926-v2`, created
September26 at21:35:36 +08:00. Initial scheduler state: **STARTING**, observed
at21:35:37. Exact ownership,01e pool/zone, one worker/one GPU request, image,
frozen_v2 replay command, SPOT/NORMAL, zero retries and both PV_AFS mounts were
verified. Actual worker hardware and measured inference are not yet verified.

See `AUTHORIZATION_REPLAY_V2.md` and the `SUBMISSION_*_REPLAY_V2.json` records.
Read-only lightweight monitoring is assigned to `monitor_heldout_replay_v2`
(gpt-6-luna), with no authority to submit, stop or retry. The worker reuses all84
saved episodes without running an environment. The objective remains incomplete
until the fixed features, statistics and final scientific report are reviewed.

## Historical v1 failure and v2 preparation

**pt-ygmo479i is FAILED**, confirmed from the scheduler. Collection and catalog
succeeded; all28 tasks / 84 episodes,856 states and772 transitions are preserved.
The failure was a standalone config-resolution bug before any feature inference:
the top-level training output path contained `${now:...}` without Hydra's `now`
resolver. Actual worker hardware was NVIDIA H100 80GB HBM3, torch2.7.1+cu128.
See `FAILURE_V1.md` for the evidence and correction.

The recovery pins only the non-inference output path and reuses the exact saved
episodes. Model, data preprocessing, inference settings, signal and labels are
unchanged. CPU validation checked all saved episode/state hashes and772 original
labels. A new regression test reproduces the actual config failure and confirms
the fix;11 tests passed in staging. The offline-only frozen_v2 entrypoint never
runs collection or resamples episodes. Expected3172 measured calls plus3warmups,
31750 Action-DiT NFE. At the end of preparation no replacement task had been
submitted; the subsequently authorized v2 submission is recorded above.

New resource authorization was requested for
`fastwam-heldout-task-replay-0926-v2`: same01e single-GPU SPOT, same image and
mounts, zero retries, four-hour timeout plus30s grace. Final validation and exact
configuration are recorded in `CPU_VALIDATION_REPLAY_V2.json` and
`SUBMISSION_PLAN_REPLAY_V2.json`. The scientific objective remains incomplete:
there are no held-out fixed-signal metrics or final verdict yet.

## Historical v1 submission

### Historical v2 authorization gate — resolved

The recovery-preparation turn was progress: the configuration bug was repaired,
all772 original labels were rechecked, and the frozen_v2 package passed11 CPU
tests. It ended at the first request for new one-attempt resource authorization.
The following automatic continuation re-read the full objective and skill,
confirmed that the v2 plan is still unauthorized, no v2 submission receipt exists,
and the replay output directory is absent. No new user authorization was received.
This is the second consecutive occurrence of the v2 authorization blocker, not
new experimental progress and not a verified wait on a running job. The goal
remained active and incomplete; no replacement job was submitted implicitly.

A third consecutive goal turn revalidated the same facts: no explicit v2
authorization in the conversation, plan authorized=false, no v2 receipt, and no
v2 output directory. The previous turn was no progress rather than a live-job
wait. All safe preparation and CPU validation are complete; real fixed features
require the new authorized GPU attempt. The goal is therefore marked blocked
on v2 resource authorization, not complete. The84 saved episodes remain intact;
no job was submitted, retried or stopped during these authorization checks.
The user's subsequent explicit authorization resolved this gate, and exactly
one v2 attempt, pt-kmntjzlr, was created. No automatic retry is authorized.

The scientific objective is **not complete**. One authorized GPU job has been
submitted: **pt-ygmo479i**, created September26 at15:50:59 +08:00. The first
post-create describe reported **STARTING** at15:51:00. Configuration verification
passed for ownership, pool/zone, one worker/one GPU, image, frozen command,
SPOT/NORMAL, zero retries and both resolved PV_AFS mounts (`/data`, `/share`).
At that initial observation, actual worker hardware and progress were not yet
verified; subsequent results are summarized above.

See `AUTHORIZATION.md`, `SUBMISSION_RESULT.json`, `SUBMISSION_DESCRIBE.json` and
`SUBMISSION_VERIFIED.json`. The first CLI invocation rejected an unsupported
output-format flag before submission; removing that flag created exactly one job.
No experiment retry or duplicate job was created. A read-only lightweight monitor
subagent (`monitor_heldout28`, gpt-6-luna) has been assigned per the user's prior
monitoring request. It has no authority to submit, retry or stop jobs.

## Prepared and verified

- Strict task3–9 in each of four suites: 28 tasks and 84 episodes, initial-state
  indices0/1/2. Hash-pinned cohort is disjoint from all 12 development tasks.
- Fixed zero-based l19 / V / relative-L2, positive error direction, four-seed
  scalar-distance mean. No feature, sign, threshold or classifier tuning.
- Original H32/N10/E16 policy collection command differs only in task-file
  selection (with a fresh output root). Original seven-dimensional float32
  K4/full16 action labels are preserved.
- Fixed-feature offline replay, original-label/distance verification, independent
  statistics, all28 task rows including undefined cases, quartiles and development
  comparison are implemented. Final scientific verdict remains a post-run review.
- `frozen_v1/MANIFEST.json` content SHA256:
  `6a79e9ddf18477b21d5b9637a105f79eb8e2e68cd1211d6eb798c38c709e16c8`.
- Source/cohort preflight, 10 CPU unit tests (including resolved Hydra config and
  a synthetic archive-to-score test), Python syntax checks and shell syntax check
  passed on the frozen snapshot. See `CPU_VALIDATION.json`.
- CPU tests do not prove GPU runtime correctness or held-out generalization.

## Authorized resource request

See `SUBMISSION_PLAN.json`: profile `loop`, workspace `share-space-01e`, pool
`computing-cluster-01e` (display `computing_cluster_01e`), one worker / one GPU,
spec `N6lS.Iu.I10.1`, SPOT / NORMAL, zero retries, four-hour timeout plus30s grace.
Both `/data` and `/share` AFS mounts are specified. Reuse the pinned image from
the previous successful audit; actual GPU and runtime are checked inside the job.

Proposed display name: `fastwam-heldout-task-generalization-0926-v1`.
Proposed output: `/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1`.

The installed create-command help was inspected. A read-only scan of the latest
100 workspace jobs on September26 found no heldout-named attempt; this is a
limited snapshot, not an exhaustive or permanent uniqueness guarantee. Recheck
immediately before submission. An unrelated H64 job was left untouched.

Fresh explicit authorization was received before creation under the
cluster-operations skill. The source snapshot and scientific settings were not
changed after authorization. No unrelated resource was modified.

## Historical completion checklist — all items now satisfied

1. Verify actual worker hardware and progress of pt-kmntjzlr using the frozen
   offline replay command, without restarting any environment.
2. Preserve all84 completed episodes, including the three failures; no resampling.
3. Collect all fixed features; verify original labels, pairing, full coverage,
   artifact hashes, fixed distances and independent statistics.
4. Review actual pooled/demeaned and per-task K4/full16 evidence; publish a short
   English report with all28 task rows, sign counts/fractions, quartiles,
   development comparison and **Task-general signal: PASS / PARTIAL / FAIL**.
5. Complete a requirement-by-requirement audit before marking the goal complete.

## Historical authorization blocker audit — resolved

The preparation turn was progress: implementation, frozen sources and CPU tests
were completed. It ended at the first explicit new-resource authorization gate.
The next automatic goal continuation re-read the objective and cluster skill,
confirmed no new authorization message, no submission receipt or expected output
directory, and revalidated the frozen source/cohort preflight. This is the second
consecutive occurrence of the same authorization blocker, not a verified wait
on a live GPU job and not new experimental progress.

A further automatic continuation re-read the full objective and skill, confirmed
that the conversation still contains no authorization for this specific request,
that `SUBMISSION_PLAN.json` remains unauthorized, and that no submission receipt
or expected output directory exists. The same blocker has now occurred on three
consecutive goal turns. Preparation and CPU verification are finished; collecting
real held-out results requires the authorized GPU run. The goal is blocked on
explicit resource authorization, not complete. No GPU job was stopped.
The user's subsequent explicit authorization resolved this blocker; the single
authorized job was submitted as documented above. Scientific completion remains
pending real outputs and the final review.
