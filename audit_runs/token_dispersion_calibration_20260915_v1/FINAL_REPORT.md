# Training-free token_dispersion_l29 → proper N: final interpretation

Primary δ=.01; predeclared coverage 90%; candidates all proper N=1,…,10. This is an offline allocation audit on 550 oracle-visited states, 12 tasks, four suites, 36 episodes. No predictor was trained, no oracle sweep was rerun, no selected-N rollout or policy change was implemented.

## Answers to the seven requested questions

1. **Can four calibration tasks generalize? Not reliably at the intended coverage.** A and B have held-out under-allocation rates 25.00% and 22.83%; C is more conservative and achieves 8.01%. The worst held-out task reaches 34.25%. A useful score relationship is not a transferable coverage guarantee.
2. **Do eight calibration tasks materially improve it? Not consistently.** Matched comparisons on identical held-out states show improvements versus some four-task tables, but not others. Held task-ID 2 remains at 32.52% under-allocation. Increasing calibration size does not resolve the task shift in this audit.
3. **Held-out mean NFE at 90%:** four-task folds A/B/C: 5.958 / 5.790 / 7.178. Eight-task folds hold0/1/2: 6.220 / 6.876 / 5.902.
4. **Held-out under-allocation at 90%:** four-task folds: 25.00% / 22.83% / 8.01%; eight-task folds: 12.39% / 8.28% / 32.52%.
5. **Severity is nontrivial.** In four-task A/B, the conditional mean deficit is approximately 2.14/2.08 steps, median 2, and maximum 5/7. In eight-task hold2 it is 2.25, median 2, maximum 6; 66.04% of under-allocated states miss by at least two steps and 39.62% by at least three.
6. **Does it dominate fixed N at comparable compute? Some fixed-N points, not uniformly.** A and B strictly dominate fixed6; eight-task hold0/hold1 dominate fixed7 and hold2 dominates fixed6. C dominates no discrete fixed-N point at primary coverage. None of the primary lookup points is dominated by a discrete fixed-N point, but these modest pointwise advantages do not establish a universal frontier or a low-risk selector.
7. **Enough to justify a true closed-loop evaluation of this frozen rule? Not as a coverage-preserving candidate yet.** The inconsistent held-task coverage and sizable deficits are substantial warnings. Report these findings before designing any separately authorized follow-up; do not implement the closed-loop rule from this audit. Offline under-allocation is not itself a measured success-rate loss, nor does offline NFE reduction establish wall-clock or success-rate preservation.

## Primary held-out results

| Calibration fold | Test states | Mean N | Theoretical NFE reduction | Under | Over | Exact | Conditional deficit mean/median/max | Under deficits ≥2 / ≥3 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 4cal_A | 332 | 5.958 | 40.42% | 25.00% | 65.36% | 9.64% | 2.145 / 2 / 5 | 59.04% / 34.94% |
| 4cal_B | 381 | 5.790 | 42.10% | 22.83% | 59.58% | 17.59% | 2.080 / 2 / 7 | 64.37% / 32.18% |
| 4cal_C | 387 | 7.178 | 28.22% | 8.01% | 81.40% | 10.59% | 1.484 / 1 / 4 | 35.48% / 9.68% |
| 8cal_hold0 | 218 | 6.220 | 37.80% | 12.39% | 70.18% | 17.43% | 1.667 / 2 / 3 | 51.85% / 14.81% |
| 8cal_hold1 | 169 | 6.876 | 31.24% | 8.28% | 79.88% | 11.83% | 1.714 / 1 / 4 | 35.71% / 21.43% |
| 8cal_hold2 | 163 | 5.902 | 40.98% | 32.52% | 57.67% | 9.82% | 2.245 / 2 / 6 | 66.04% / 39.62% |

Repeated states across folds are not pooled as independent samples. A/B/C calibrate task IDs 0/1/2 respectively, one per suite; hold0/1/2 test the named task ID using the other two IDs per suite for calibration.

Task-macro mean N / under-rate is A 6.075 / 23.26%, B 6.065 / 23.49%, C 7.441 / 6.90%, hold0 6.586 / 11.17%, hold1 6.993 / 6.82%, hold2 6.064 / 31.71%. Suite-macro equals task-macro here because each suite has the same number of held-out tasks; both are saved separately.

## Important calibration caveat

The specified threshold criterion constrains the entire score prefix for each N, not the disjoint score band actually assigned to N by the smallest-accepted-N mapping. Consequently, even the **combined calibration mapping** can exceed the nominal 10% under-rate: A/B/C 15.60% / 14.20% / 7.98%; hold0/1/2 12.05% / 15.75% / 15.50%. This is a property of the requested criterion, not evidence that an individual threshold violated its constraint. All 18 tables were independently verified for the largest valid tied-score prefix, minimum support 10, monotonicity, and N10 fallback; no repair or held-out tuning was applied.

Coverage 80%/95% is sensitivity only. Four-task A/B/C at 95% give mean N 7.114 / 6.428 / 7.997 and held-out under 13.25% / 16.01% / 3.88%; eight-task hold2 still has 19.63% under at 95%. These findings are not used to replace the primary rule or choose a winning fold.

## Provenance and evidence

- Job `pt-hly4pbdf`: SUCCEEDED, 2026-09-15 15:21:34–15:32:37 +08; one observed H100 80GB Spot GPU; automatic retries zero.
- Frozen source and resolved command: [SUBMISSION.md](SUBMISSION.md). Model source matches the δ=.01 oracle-audit version.
- All 550 labels checked against saved proper-N normalized action chunks, with strict RMSE <.01 and candidates 1,…,10. This was a CPU check of existing curves, not a new GPU sweep.
- Raw images, raw/normalized proprio and recreated initial noise match original hashes. Runtime capture checks latent equals noise in model dtype, timestep 1000, exactly one Action-DiT call and finite layer29 score. Full historical conditioning tensor hashes were not saved, so historical bitwise conditioning equality is not claimed.
- Four-suite preflight passed; its four records were reused in the full extraction. Total logical extraction forwards: 550. Final one-step actions were discarded.
- Independent table/prediction verifier: 550 states, 18 tables, 4,950 lookup predictions, six splits. Additional independent read-only recomputation from saved predictions passed for all held-out/per-task metrics, deficit fields, task/suite macros and matched 4-vs-8 metrics. Focused tests: 8 passed.
- The prior 295-state hidden-feature ridge result (Spearman ≈0.676) is historical only; prior scalar ≈0.618. These are different data and folds, not matched allocation-frontier baselines. No ridge was retrained and no mismatched overlay was used.

## Complete artifacts

Authoritative raw and analysis root: `/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1`.

- [Generated detailed report](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/REPORT.md): all primary per-task rows and matched four-vs-eight comparisons.
- [Threshold tables](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/threshold_tables.csv), with 18 split/coverage frozen JSON tables beside them.
- [Held-out predictions](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/heldout_predictions.csv), with split-specific label-blind files written before label evaluation.
- [All metrics and baselines](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/heldout_metrics.csv): fixed1–10, calibration-only ceil(median N*), oracle, lookup80/90/95.
- [Per-task metrics](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/per_task_metrics.csv), [macro metrics](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/macro_metrics.csv), [matched 4-vs-8](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/matched_4_vs_8.csv), [task splits](/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/analysis/splits.json).
- Six separate `*_frontier.png` files in the analysis directory, all visually inspected; no repeated-fold state pooling.

The loop-cluster-operations skill governed frozen-source submission, actual hardware verification, real-progress checks, and final-state/artifact checks. It did not alter the calibration rule.
