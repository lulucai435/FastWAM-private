# Missing36 supplement status

Prepared under the user's revised scope: only the 36 missing episode-initial
current KV caches, no existing-state overlap controls, no old action/future/current
KV numerical equality gate. The earlier exact-replay recovery is superseded for
this supplement; all historical artifacts remain unchanged.

Four static scope tests, Python compilation and shell syntax checks passed.
The user authorized one 01e single-GPU SPOT attempt, one hour, zero retries,
with both /data and /share AFS mounts. Job `pt-4zo5ysvz` SUCCEEDED at
2026-09-25 20:54:40 +08:00 after 6m37s. Actual hardware was one H100 80GB HBM3.
All 36 caches were exported, with 3 warmups + 36 measured calls / 390 Action NFE.
Resolved resources, image, frozen launcher, both AFS mounts and zero retries
were verified.

Collection and full-cohort review passed. All 372 B entries are finite; exactly
36 were supplemented and the original 336 are unchanged. A/C and labels were
preserved. All aggregate and per-task A/B/C statistics were checked with the
independent implementation. See RESULTS.md and REVIEW_COMPLETE.json.

Specificity: PASS within this frozen cohort and the tested controls. A K4 rho
0.600929 vs B -0.217729 vs C 0.006480 ± 0.046655; task-demeaned A remains 0.537748.
In-sample layer selection, dependent transitions, task-level exceptions and
separate-process supplement provenance are reported. No cross-process numerical
equivalence or prospective deployment safety is claimed.
