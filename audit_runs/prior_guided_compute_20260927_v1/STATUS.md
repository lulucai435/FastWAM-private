# Prior-guided compute sweep — complete

Job `pt-6s9idvd9` succeeded: September27, 2026 02:33:20–02:50:21 +08:00,
elapsed17m01s, zero retries, one NVIDIA H10080GB on `computing-cluster-01e`.
All772 prior-bearing states /28 tasks /84 episodes completed. Observed measured
Action-DiT calls:42,460; metadata-counted warmup calls:30; total42,490.
Measured compile-graph additions:0. No environment rerun, training, classifier
or adaptive closed-loop execution occurred.

Final English report: [RESULTS.md](RESULTS.md).
**Single-scalar compute allocation: PARTIAL.**

At delta0.01: mean N*=6.143782, median6, theoretical Action-DiT reduction38.56%,
pooled rho0.480719, task-demeaned rho0.430073, positive in26/28 tasks.
The signal supports ranking compute demand, but same-range task heterogeneity
and untested allocation/closed-loop behavior preclude a universal allocator claim.

All four deltas, all error curves and task/bin tables are in `verified_analysis_v1`.
This local numerical review reread all raw bundles and source/config/input hashes.
`scientific_review.py` independently checked errors, labels, signals, ranks,
task/bin metrics and CSV values. `finalize_audit.py` checked final report tables,
links and terminal job evidence. `REVIEW_COMPLETE.json` records the final audit.
All explicit objective requirements are covered in `COMPLETION_CHECKLIST.md`.

The frozen GPU source/harness and raw outputs were not changed during review.
Preparation, CPU tests, draft plans and pending-verdict drafts are historical;
they are superseded by the final report/review marker. Monitoring is no longer
needed; no additional resource is authorized or required for this objective.
