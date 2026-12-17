# Joint-path sanity status

## Final collection (supersedes the historical progress below)

Experiment complete and independently verified. Job `pt-rgbfwnnu`: SUCCEEDED;
completion time 2026-09-25 02:44:35 +08:00. Baseline 34/36 (94.44%); joint 35/36
(97.22%). Matched outcomes: 34 both success, 0 baseline only, 1 joint only,
1 both fail. All 72 episode hashes and 758 plans independently checked
(391 baseline, 367 joint). Policy sanity: PASS under the predeclared practical
criterion, not a claim of statistical equivalence or superiority.

Final English report: [RESULTS.md](RESULTS.md). Independent collection:
[COLLECTION_VERIFIED.json](COLLECTION_VERIFIED.json). C_A=7.135 ms, C_C=9.716 ms,
ratio 1.3618, overhead 36.18%, for prepared transformer prefill only.

Earlier JOB_STATUS.json, STARTUP_VERIFIED.json, PREPARATION_VERIFIED.json and
PARTIAL_RECHECK.json are historical snapshots, not current completion status.
All preparation milestones are now complete. No raw or frozen artifacts were
modified. No new GPU task was submitted. The recommended KV_future1 vs
KV_curr(t+16) follow-up requires separate authorization for a new GPU job.

## Historical progress (retained for provenance; no longer current)

Goal status: ACTIVE. The user selected E16 and authorized submission.
Latest collection milestone: baseline completed all 36 episodes, with 34 successes
(94.44%). Its completion manifest and all episode hashes were verified; independent
CPU recheck passed all 391 plans. Joint process has started and its H100 preflight
passed, but has not yet completed an episode. This is a fresh baseline, not the
historical E16 SR; no paired policy verdict is available yet.
Job `pt-rgbfwnnu` was submitted at 2026-09-25 01:54:53 +08:00.
At 02:00:52 +08:00 the worker API reports Running; real baseline log/config/runtime
artifacts exist and preflight passed. Job describe still returns stale QUEUEING.
Actual H100 80GB HBM3, torch2.7.1+cu128, CUDA12.8 and E16/H32/N10/shift5 with
emulate_precision_casts=false are verified. Initial compile/warmup is underway;
Warmup subsequently completed and real rollout progress was verified: baseline
`libero_10/task0/episode0` was saved complete, with its artifact hash checked.
See STARTUP_VERIFIED.json for the earlier startup observation.
Resolved worker request, pool, SPOT/NORMAL, both exact PV_AFS mounts, command and
zero-retry settings were verified. Runtime collection is pending; no policy-sanity
outcome exists yet. GPU identity is verified from the framework startup log.
One SPOT GPU, 3-hour maximum execution, zero retries; see SUBMISSION_PLAN.json.

Completed local work:

- Verified all 174 frozen production-source files and the exact 36-episode input
  census; saved `MATCHED_INPUTS.json` without importing historical successes.
- Recomputed C_A/C_C from 120 raw matched samples per path. See
  `TIMING_REUSED.json`: C_A=7.13498785 ms, C_C=9.71627040 ms, overhead=36.1778%.
- Added `summarize.py` for full coverage checks, overall/per-suite/per-task SR,
  matched outcomes, verified-input first-plan RMSE, and English Markdown rendering.
- Ran `test_summarize.py`: **21 synthetic CPU tests passed**; see
  `analysis_tests.xml`. Negative tests reject incomplete/duplicate episodes,
  mismatched inputs/settings, recorded future-KV use, extra prefills, invalid masks,
  precision-cast changes, and nonfinite actions. Equal aggregate SR with excessive
  episode disagreement does not pass the proposed practical criterion.

The analysis module checks supplied records, not live model calls. A collector
must verify saved artifact hashes, and a tested rollout adapter must obtain real
structural counters. Neither synthetic records nor passing unit tests establish
that the joint policy preserves behavior.

Remaining work:

1. Verify actual GPU hardware and real rollout progress when the worker starts.
2. Run both full matched 36-episode collections using production compiler numerics.
3. Independently collect/verify raw outcomes and finalize the requested report.

The rollout adapter/runner and finalizer are implemented and frozen in `frozen_v1`:
content SHA256 `8fe3ae89fd30b25d43fc6dcd4fc974e949e2615fdac6d1ed829fef7f4baacb94`.
35 harness/analysis tests and 19 tiny-model regression tests passed. CPU source
and harness preflight, shell syntax, simulator imports and E16 config checks passed.
These checks do not substitute for worker GPU validation or complete rollouts.

No precision-cast modification, kernel diagnosis, old-probe rerun, or production
model edit was made. The full objective remains incomplete.
