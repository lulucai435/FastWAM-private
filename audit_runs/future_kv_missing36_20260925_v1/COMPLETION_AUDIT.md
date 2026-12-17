# Completion audit

The original Future-KV Specificity Audit objective is complete under the user's
explicitly revised missing-cache policy (no existing-state overlap replay and
no old action/KV numerical equivalence gate).

- The authorized GPU job succeeded and exported all 36 missing initial current caches.
- All 372 B scores are finite; the original 336 B entries are unchanged.
- Fixed layer19/V/relative-L2 was retained; no candidate reselection.
- A/C and original action-derived K4/full16 labels are preserved.
- Same-task, different-episode wrong pairing covers all 372 transitions across 64 assignments.
- K4, task-demeaned and full16 correlations, reliable/stale AUROC/AP, and per-task signs are reported.
- All A/B and 64 C aggregate/per-task metrics were checked with the independent implementation.
- Independent raw-tensor recomputation of all 36 supplemented B distances passed with maximum absolute error 0.0; see DISTANCES_VERIFIED.json (72 source/target bundle hashes verified).
- The final English report contains the requested five-column comparison table and a reviewed Specificity: PASS verdict.
- In-sample selection, correlated transitions, task exceptions, separate-process supplement provenance and realization-time signal availability are explicitly documented.
- No environment rerun, classifier, training, old artifact overwrite, or renewed compiler diagnosis occurred.

Evidence: JOB_COMPLETE.json, FULL_SUMMARY.json, complete_B.npz, COMPARISONS.json,
REVIEW_COMPLETE.json, DISTANCES_VERIFIED.json and RESULTS.md in this directory.
The earlier frozen failure and preliminary artifacts are preserved; the former
pending recovery status is superseded by these results.
