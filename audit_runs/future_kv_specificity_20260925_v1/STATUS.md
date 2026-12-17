# Future-KV specificity audit — status

## Current result — supersedes the historical status below

The user explicitly removed overlap-control / old-output equivalence requirements
and authorized a targeted missing36 supplement. Job `pt-4zo5ysvz` succeeded;
all 36 initial current caches were collected, completing B on all 372 transitions.
Original A/C, labels and the 336 existing B entries are unchanged.

The reviewed conclusion is **Specificity: PASS**, descriptively within this
frozen cohort and the tested controls. Final English report and verification:
[RESULTS.md](../future_kv_missing36_20260925_v1/RESULTS.md),
`../future_kv_missing36_20260925_v1/REVIEW_COMPLETE.json`.
Use the revised collector `collect_missing.py` in that directory, not this
directory's historical exact-overlap `merge_recovery.py` / `finalize_scores.py`.
The historical failure, frozen scripts and preliminary results below remain
preserved for provenance; their pending/blocked statements are superseded.

## Historical status of the original recovery attempt

The authorized recovery job `pt-gfoemmuj` FAILED at 2026-09-25 17:57:10 +08:00
after 7 min 22 s. The first overlap control raised `Replayed action changed`
before either KV equality check or any state export. Zero of 36 missing caches
were recovered. Existing CPU results are retained; the full audit is incomplete.
See `FAILURE_v1.md` and `JOB_FAILURE.json`. No retry is authorized or submitted;
`AUTHORIZATION.md` covered only this attempt. `BLOCKED_AUDIT.md` is historical.

## Scope and outstanding requirement

The objective is the full A/B/C audit on all 372 frozen E16 transitions, using
fixed layer19/V/relative-L2. No environment rerun or classifier. The full goal is
NOT complete and no final PASS/PARTIAL/FAIL verdict has been assigned.

The sole missing data are current(t) caches for the 36 episode-initial states.
The previous extractor intentionally archived current only for has_previous
states. Full B must not be replaced with the 336-pair subset.

## Completed CPU work

- All 1,860 previous raw bundles hashed and reread; all 12 tasks / 372 transitions.
- Fixed-layer A reproduced from raw KV against the previous score archive.
- All within-task source/target distances computed for the four future-noise seeds.
- 64 fixed randomized wrong-pair assignments, all same-task and cross-episode.
  Sampling is with replacement, not a bijective shuffle.
- Every diagonal and one off-diagonal entry per donor/seed checked by direct
  subtraction; maximum error 1.1102230246251565e-15.
- B computed for the 336 available predecessor/realization pairs. Diagnostic A
  and C evaluated on the identical subset, clearly separated from full-cohort A/C.
- All A/B/C summary and per-task metrics independently recomputed with the
  previous independent statistics implementation.
- 10 new unit tests passed (5 distance/pairing tests, 5 reporting/metric tests).
- New Python modules compile; recovery launcher passes `bash -n`.

Numerical output: [preliminary results](cpu_v1/PARTIAL_RESULTS.md),
`cpu_v1/PARTIAL_SUMMARY.json`, `cpu_v1/fixed_scores.npz` (including donor identities).
The independent collection audit passed: all 408 original input files hashed,
all 372 original action residual labels recomputed, all 23,808 donor assignments
checked, plus 48 raw C distances and 12 raw B distances independently recomputed
across all tasks. Evidence: `cpu_v1/CPU_VERIFIED.json`. This is representative
independent raw-control verification, not a second read of every randomized pair.

Full-cohort A AUROC 0.876791; C AUROC 0.511559 ± 0.031807 across assignments.
On the matched 336-pair diagnostic subset, A AUROC 0.864091 and B AUROC 0.431452.
These preliminary results support pairing specificity, but do not close the
missing full-cohort B requirement or establish held-out/causal validity.

## Authorized recovery failed; diagnosis recorded

- Frozen snapshot: `frozen_v1`.
- Content SHA256: `6dab568ad985441366b321e41a595a7a23395ed9f918184fcc1e4409ad6f17e3`.
- CPU preflight passed: pinned production/harness source, all selected original
  inputs, exact missing-state census and 12 one-per-task overlap controls.
- Hydra overrides are AST-identical to the prior successful extractor.
- Model/latent/action/current/future replay equality gates remain unexecuted
  until the explicitly authorized GPU job runs; no GPU preflight is claimed.
- 36 missing-state replays + 12 overlap controls, all seed71; 48 measured joint
  prefills / 480 Action-DiT NFE, plus three warmups / 30 NFE.
- Verified pool `computing-cluster-01e`, one SPOT GPU, 3600-second bound plus
  30-second kill grace, zero retries, both `/data` and `/share` mounts.
- Installed SCO create options inspected; exact-name query returned no jobs before
  submission. Exactly one job was then created: `pt-gfoemmuj`.
- Resolved one-worker/one-GPU spec, frozen command/image, SPOT/NORMAL scheduling,
  zero retries and both typed `PV_AFS` mounts verified in `SUBMISSION_VERIFIED.json`.
- Startup log verifies one NVIDIA H100 80GB HBM3 (81559 MiB), CUDA available, and
  CPU preflight passed. Evidence: `STARTUP_VERIFIED.json`. Compilation/warmup and
  first extraction still require live-progress confirmation.
- Read-only low-cost monitor `/root/monitor_future_kv_reliability` tracks this job.
  It is not authorized to retry, change resources or relax equality gates.

Exact authorization target: [AUTHORIZATION_REQUEST.md](AUTHORIZATION_REQUEST.md)
and `SUBMISSION_PLAN.json` (`authorized=true`); approval: `AUTHORIZATION.md`.
No prior-job authorization was reused.

## Remaining steps

1. Authorization, duplicate check, one submission, resolved settings and actual
   hardware verification are done.
2. Warmup passed, but first-control action equality failed. Obtain direction on a
   revised diagnostic that saves action/KV differences before aborting, and new
   explicit authorization before any further GPU submission. Do not relax gates.
3. Collect successful job evidence; run `merge_recovery.py` with the exact output
   directory. It requires all 36 caches and all 12 exact overlap controls.
4. Run `finalize_scores.py`, review full-cohort effect sizes and per-task results,
   write the final English report with a justified Specificity PASS/PARTIAL/FAIL.
5. Independently verify all new B distances, all full metrics, report hashes and
   objective requirements before marking the goal complete.
