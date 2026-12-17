# Future-KV specificity audit — final results

**Specificity: PASS (descriptive, within this frozen cohort and the tested controls).**

Matched Future→Real is substantially stronger than Current→Real and same-task wrong-episode Future→Real. The association survives task demeaning and the full16 label. These results support pairing-specific future-realization consistency beyond the tested generic-drift control; they do not prove causality or deployment safety.

## Setting and labels

All 372 adjacent E16 transitions from 408 frozen planning states, 36 episodes, 12 tasks and four LIBERO suites. The 33 successful and three failed episodes are all retained. Fixed layer19 (zero-based), V, all 98×3072 entries, relative L2 with the next-current norm as denominator; no new layer search, environment rerun or classifier.

- A: D(future1(t), current(t+16)).
- B: D(current(t), current(t+16)).
- C: D(future1(j), current(t+16)), where j is from the same task but a different episode.

A/C average four scalar distances for future-noise seeds71–74. B uses current seed71. C uses 64 fixed assignment seeds1000–1063, sampling eligible donor transitions uniformly with replacement (not a bijective shuffle). Every wrong pair is same-task and cross-episode. C reports the mean and sample SD of 64 separately computed metrics, not a metric of averaged C scores. SD is not a confidence interval.

K4 is the normalized seven-dimensional action RMSE between old[16:20] and new[:4]; full16 compares old[16:32] with new[:16]. Reliable means strictly K4 < 0.1: 298 reliable / 74 stale. Distances have the declared stale-positive direction; classification uses negative distance for reliable and positive distance for stale. Task demeaning subtracts within-task raw means before computing Spearman.

## Main comparison — identical 372 transitions

| Signal | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|
| A: Future → Real | 0.600929 | 0.537748 | 0.876791 | 0.964568 |
| B: Current → Real | -0.217729 | -0.227381 | 0.420551 | 0.762209 |
| C: Wrong Future → Real | 0.006480 ± 0.046655 | -0.013411 ± 0.037549 | 0.511559 ± 0.031807 | 0.831962 ± 0.014874 |

The reliable-class prevalence is 0.801075; a high reliable AP alone is therefore insufficient evidence. The correlations, AUROC, and stale-class AP provide complementary checks.

## Full16 and stale-class metrics

| Signal | Full16 rho | Task-demeaned full16 rho | Stale AUROC | Stale AP |
|---|---:|---:|---:|---:|
| A: Future → Real | 0.585253 | 0.575856 | 0.876791 | 0.589535 |
| B: Current → Real | -0.146903 | -0.235798 | 0.420551 | 0.197859 |
| C: Wrong Future → Real | 0.000060 ± 0.043228 | -0.001365 ± 0.035222 | 0.511559 ± 0.031807 | 0.199959 ± 0.015522 |

Stale prevalence is 0.198925. Reliable/stale AUROCs agree because both score direction and positive class are reversed.

## Per-task direction

| Task | Transitions | A K4 rho | B K4 rho | C K4 rho (mean ± SD) |
|---|---:|---:|---:|---:|
| libero_10/task0 | 54 | 0.445855 | -0.065676 | 0.019982 ± 0.118007 |
| libero_10/task1 | 75 | 0.657667 | -0.370071 | -0.106273 ± 0.100736 |
| libero_10/task2 | 68 | 0.703325 | -0.529221 | 0.007182 ± 0.112169 |
| libero_goal/task0 | 20 | 0.515789 | 0.451128 | 0.103571 ± 0.229461 |
| libero_goal/task1 | 13 | 0.593407 | -0.120879 | -0.178228 ± 0.244962 |
| libero_goal/task2 | 13 | -0.082418 | 0.175824 | 0.089372 ± 0.266563 |
| libero_object/task0 | 25 | 0.220000 | -0.036154 | 0.006310 ± 0.168241 |
| libero_object/task1 | 21 | 0.288312 | -0.002597 | 0.013718 ± 0.208311 |
| libero_object/task2 | 18 | 0.314757 | 0.442724 | 0.049665 ± 0.207220 |
| libero_spatial/task0 | 14 | 0.384615 | 0.226374 | -0.148558 ± 0.240393 |
| libero_spatial/task1 | 36 | 0.654826 | 0.066409 | -0.145230 ± 0.164445 |
| libero_spatial/task2 | 15 | 0.207143 | 0.353571 | -0.147712 ± 0.238685 |

A has 11 positive and one negative task-level correlation; B has six positive and six negative. C has 5.03125 ± 1.60326 positive, 6.93750 ± 1.57233 negative, and 0.03125 ± 0.17537 zero correlations per assignment, with none undefined. A exceeds B in 9/12 tasks, not every task: B exceeds A in libero_goal/task2, libero_object/task2 and libero_spatial/task2. A is slightly negative on libero_goal/task2.

## Interpretation

A−B: K4 rho 0.818658, demeaned rho 0.765129, reliable AUROC 0.456240, reliable AP 0.202359.

B has a modest inverse association, not literally zero information. Even reversing B’s direction yields AUROC 0.579449, below A’s 0.876791. The tested generic state-drift distance does not reproduce A’s strong positive association.

Wrong pairing largely removes the pooled and task-demeaned association. Across all 64 assignments, C’s maximum K4 rho is 0.140837 and maximum reliable AUROC is 0.601533, both below A. These are randomization descriptors, not formal p-values.

PASS reflects agreement across pooled, task-demeaned, full16 and classification comparisons, plus mostly consistent task-level direction. It does not assert universal task-level superiority. The fixed layer was previously selected on this cohort, transitions within episodes are dependent, and no held-out validation or population confidence interval is claimed. The signal requires current(t+16), so this is an association audit at realization time, not proof that it can be computed prospectively at t.

## Missing36 supplement and execution

Job pt-4zo5ysvz succeeded at 2026-09-25 20:54:40 +08:00, runtime 6m37s, one H100 80GB HBM3, torch2.7.1+cu128/CUDA12.8, SPOT, zero retries. The original BF16 compiled, first-frame-causal joint three-slot path was retained: H32/N10/shift5, action seed42, future seed71. 36 measured calls plus three warmups completed 390 Action-DiT evaluations; no environment or training steps.

Per explicit user instruction, the 36 missing episode-initial current caches were extracted without existing-state overlap controls or old action/KV numerical equivalence gates. Only these 36 B entries were filled. The original 336 B values, A/C scores and action-derived labels are unchanged. The supplement has separate compiled-process provenance; cross-process bitwise equivalence is not claimed. The original 336-pair matched-subset results show the same qualitative ordering, without using supplemented sources.

## Verification and artifacts

Frozen source/model/input provenance, all 36 supplement-file hashes and state identities, tensor shape/dtype/finiteness, lossless serialization and 36 next-current reference bundle hashes were checked. The collector verified unchanged existing B values. Publication rechecked all A/B and 64 C aggregate and per-task statistics with the independent implementation, all 23,808 donor constraints, and exact A/C summary preservation. No numerical overlap replay gate was reintroduced.

- `FULL_SUMMARY.json`: numerical collection, all main/per-task metrics and every C assignment; its scientific-review flag reflects the pre-review collection stage.
- `COMPARISONS.json`: A−B, A−C, and the direction-reversed B AUROC check.
- `complete_B.npz`: all 372 B values, ordered transition keys and a 36-entry supplement mask.
- `REVIEW_COMPLETE.json`: reviewed verdict, requirement checklist and artifact hashes.
- Original A/C scores and donor identities: `../future_kv_specificity_20260925_v1/cpu_v1/fixed_scores.npz`.
- Raw supplement: `/data/ckpt/FastWAM/audits/20260925_future_kv_missing36_v1`.
