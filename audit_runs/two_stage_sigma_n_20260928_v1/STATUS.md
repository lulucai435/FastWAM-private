# Two-stage sigma → N audit — Phase A complete and reviewed

## Current status — 2026-09-28

pt-su5qdf1o SUCCEEDED: 01:49:06–02:10:04 Asia/Shanghai, 20m58s.
All 772 raw states and derived analysis independently reviewed; checks passed.
See PHASE_A_RESULTS.md, JOB_COMPLETION.json, analysis_a_v1/SUMMARY.json and
analysis_a_v1/ANALYSIS_REVIEW.json. Interpretation: s→sigma PARTIAL (rho=.4416,
task-demeaned=.3908, 24/28 positive tasks). Held-out g action failures:32/772;
no direct reuse. All 28 mappings select [.8,.9,.9,.9,1] across their own five bins.
Phase B requires 828 unique pairs, 38,088 nominal measured NFE plus uncosted
preflight/warmup. GPU adapter and separate authorization remain pending.
No Phase B was submitted; the full two-stage goal is not complete.

## Submission record (superseded runtime status)

The user explicitly authorized Phase A with "授权提交". Submitted exactly one job:
pt-su5qdf1o, latest observed state STARTING (initially CREATING). One GPU / computing-cluster-01e / SPOT NORMAL /
zero retries / two-hour cap. Resolved command, image, ownership, GPU request and
both /data and /share PV_AFS mounts verified. No Phase B or retry is authorized.

Authorized frozen_v1 pins the unchanged reviewed source, inputs, configuration and
current harness. All 25 frozen CPU tests passed (19 audit tests plus 6 actual-source
initialization tests), as did shell syntax. See FROZEN_RECORD.json,
FROZEN_CPU_TESTS.json, JOB_SUBMITTED.json and SUBMISSION_VERIFIED.json.
prepared_v1 remains untouched and unauthorized.

Phase A: 772 states / 28 tasks / 4 suites; 77,200 measured + 30 warmup Action-DiT NFE.
Output: /data/ckpt/FastWAM/audits/20260928_two_stage_sigma_a_v1.
No real results yet; live hardware and progress remain to be confirmed after
scheduling. No environment rollout or adaptive closed-loop is included.

The authorization blocker is resolved, but the full goal is not complete. Remaining:
collect/review Phase A; freeze held-out mappings and enumerate Phase B pairs/cost;
finish the first-forward GPU adapter and baseline validation; obtain separate
Phase B authorization; run/review held-out comparisons and write the final report.
The product goal tool does not expose a manual active/resume status transition.

## Historical preparation record (superseded authorization status)

Authorization boundary revalidated on the third consecutive goal turn: current
working Python files match CPU_EXTENDED_CHECKS.json (25 passed CPU tests), the
prepared plan still has gpu_authorized=false, no authorized frozen_v1 exists,
and the declared Phase A output is absent. The two earlier turns completed the
available Phase A preparation and CPU-only alternatives, not scientific results.
The next Phase A execution requires explicit user authorization under
loop-cluster-operations. Automatic goal continuations are not that authorization.
No job has been submitted by this audit. Goal is blocked, not complete or paused.
Replying with explicit Phase A submission authorization permits the declared
single-worker/single-GPU SPOT attempt; it does not authorize Phase B or retries.

New objective read in full from the 2026-09-28 handoff. Previous pre-Action audit
is complete and unchanged; this is a distinct goal using first-Action layer29 d.

Reused cohort pinned:772 states /28 tasks /4 suites, original images/prompts/8D
normalized proprio, previous H32 chunks, epsilon and s. No new inference results.
PROTOCOL.md covers both phases, conservative suffix labels, grid sigma independent
of N, explicit infeasibility, task-held-out g and N fitting, and reporting metrics.

Implemented Phase A collector using unchanged production inference/scheduler:
positive sigma .1..1 at fixedN10, standard fresh sigma1 branch as reference,
sigma0 old-tail comparison with no calls. Observes actual first inputs/timesteps
and NFE. Cost77,200 measured+30 warmup. Source copied unchanged from the reviewed
prior-guided source; default production scheduler shift5 retained.

Implemented training-task-only5-bin90%-quantile monotone mapping with task-balanced
weights; outer-fold pair planning applies the same outer g to both train/test.
This avoids outer-label leakage through globally OOF training-state sigma choices.

prepared_v1/RUN_PLAN.json explicitly prohibits GPU use. CPU tests cover suffix
thresholds/infeasibility, initialization, direct reuse, heldout-label perturbation,
actual scheduler baseline identity and first-timestep equality across independent N.
CPU_PREFLIGHT.json records final test results and actual CPU BF16 schedule examples.
The prepared_v1 snapshot remains untouched and unauthorized; it records the initial
14-test preflight. Later CPU-only work in the working harness is covered separately
by CPU_EXTENDED_CHECKS.json and will be copied into the eventual authorized freeze.
No Phase A/B job submitted and no new model calls; fresh Phase A authorization is
required under the cluster-operations skill. See SUBMISSION_PLAN.md.

Additional CPU preparation: analyze_a.py produces Phase A suffix labels, pooled/
task-demeaned/per-task associations, direct-action vs conservative-direct-reuse
statistics, within-s task spread, outer g mappings and deduplicated Phase B pairs.
review_a.py independently checks raw hashes/initializations/errors/timesteps, a
discrete-CDF reference for g, fold isolation, metrics and bin spread. Synthetic
end-to-end tests exercise both the good path and corrupted artifacts; these are
not real LIBERO results. Float32 threshold equality is explicitly tested as failure.

refinement.py implements only the Phase B continuation core, accepting an ALREADY
EXECUTED first velocity/hidden tensor. CPU nonlinear-denoiser tests prove its ten
independent schedules match ten standalone candidates exactly, with1+45=46 physical
calls instead of55 logical calls. d uses the frozen all32-token layer29 formula.
This is NOT yet the GPU model adapter or a GPU baseline-equivalence proof; both
remain required. The new tests do not replace the pending real audit.

Remaining for the full goal: authorize/freeze/submit Phase A; independently review
all sigma errors and label/mapping statistics using the prepared CPU pipeline;
implement and test the Phase B GPU first-forward d adapter/baseline equivalence;
enumerate needed pairs and
obtain Phase B authorization; run proper N sweeps and task-held-out comparisons;
review NFE/unsafe decisions/task heterogeneity; publish English final report with
all three verdicts. No final adaptive closed-loop. Full objective remains intact;
resume after the Phase A authorization boundary is resolved.
