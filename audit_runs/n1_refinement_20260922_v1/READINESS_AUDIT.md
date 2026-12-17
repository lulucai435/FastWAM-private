# Readiness audit — not a completion claim

Historical pre-submission record. Superseded by `COMPLETION_AUDIT.md` and
`RESULTS.md`: job `pt-632p5jom` succeeded and all 144 episodes passed final review.

The objective remains the complete four-method matched closed-loop N1 audit in
`/data/codex-persistent/home/attachments/fc6a7afd-14d7-4af2-b159-2760a805d69b/pasted-text-1.txt`.
No scientific N1 result is available yet. Resource authorization is pending.

## Current authoritative evidence

- Re-read the original objective and the actual planned submission.
- All 15 frozen manifest entries match their hashes; manifest SHA256 is
  `30cda6924588a1a7c42d3ced0e9f65256cb490851ddac8fc8d416628e8186d73`.
- Frozen N1 policy, runner and analyzer match their current implementation files.
- JUnit files report 94 combined regression tests and 47 N1-specific tests, each
  with zero failures, errors and skips. These suites overlap; do not sum them as
  141 distinct tests. The latter also checks the report's six primary result rows.
- Catalog contains exactly the same 36 suite/task/initial-state identities.
- Every staged existing-result/provenance file matches both its pinned digest
  and original artifact. Existing baselines have not been rerun.
- No local N1 submission record or declared N1 output directory exists.

## Requirement-to-evidence checklist

| Requirement | Prepared evidence | Evidence still required for completion |
| --- | --- | --- |
| Exactly four N1 methods, sigmas 0.75 and 0.50 | Explicit METHOD_SPECS, no extra dispatch | 36 complete unique real episodes per method, 144 total |
| Same H32/E10 and released settings | Frozen evaluator/model, matched catalog, unchanged config overrides | Worker runtime/config/source/asset checks and actual action traces |
| Proper single step sigma→0 | CPU tests including real tiny DiT; deltas exactly -0.75/-0.50 | Released-model per-plan NFE, timestep and delta records |
| Exact four initialization equations | Core checks and mutation-rejection tests | Every real plan's noise/prior/initial-flow equality |
| Tail alignment and last ten zero rows | Own-action clone and A[10:32]→p[0:22] checks | Every real previous-prior record independently reconstructed |
| One N10 bootstrap, then permanent N1 | Policy factory, runtime counting and reset tests | Exactly one bootstrap per episode and total NFE=10+(plans-1) |
| Self-contained after bootstrap | No external teacher input; own previous generated output | Real plan lineage and NFE/call counts |
| No probes, gating, adaptation, training or baseline reruns | Fixed paths/config; no baseline replay call; analyzer rejection tests | Runtime source hashes/flags and measured traces |
| Actual synchronized Action and full-plan timing | Reused tested timing hooks, compile guard, toy runtime tests | Positive finite real timings, zero in-timer compilation |
| Bootstrap included in totals, excluded from steady N1 | Synthetic 144-episode analyzer test | Summed real calls/NFE/timings, separated warm-up/load/env |
| Existing N10/N2 reused unchanged | Provenance hashes, copied old verified summary | Final report references those exact values, no new baseline runs |
| Speedup and reduction | Existing measured denominator and tested arithmetic | All four measured N1 totals; hardware/software compatibility |
| Prior attribution at both sigmas | Paired tables and discordant-episode lists implemented | Real paired outcomes for both sets of 36 episodes |
| Full report and scientific conclusions | English report renderer tested | Raw-result recheck, populated report and qualified interpretation |

Preparation is complete; runtime requirements are not. The previous goal turn
made implementation/test/freeze progress. This continuation added a verified
readiness audit but cannot start GPU execution without approval of the exact
target in `PLANNED_SUBMISSION.json`. Automatic goal continuation is not that
approval. No alternate paid job, replacement, new policy or narrowed goal is
substituted for the requested experiment.
