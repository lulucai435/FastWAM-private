# Joint-path policy sanity and one-pass timing

**Policy sanity: PASS. Recommended to proceed to KV_future1 vs KV_curr(t+16): YES.**

Job `pt-rgbfwnnu` succeeded on September 25, 2026 at 02:44:35 +08:00. Independent CPU collection verified all 72 episode files and all 758 plans (baseline: 391; joint: 367), including hashes, frozen inputs, schedules, execution prefixes and structural attention records.

## Setting and purpose

Test whether adding two future-noise slots to one Video-DiT prefill preserves policy behavior when Action-DiT still reads **current KV only**. Baseline uses `[current]`; joint uses `[current, noise1, noise2]`. Current cannot attend to future slots. Future slots are noisy representations, not denoised future predictions.

Four LIBERO suites, 12 tasks, three fixed initial states per task: **36 closed-loop episodes per method**, both freshly rerun on the same H100. H32 / Action N10 / **E16** / flow shift 5 / action seed 42; identical checkpoint, initial states, simulator settings and preprocessing. Production BF16 compiled path, `emulate_precision_casts=False`; joint future-noise seed 71. No old extra-probe rerun or precision-cast modification.

## Success rates

| Coverage | Baseline | Joint-current-only |
|---|---:|---:|
| Overall | 34/36 (94.44%) | 35/36 (97.22%) |
| LIBERO-Long (`libero_10`) | 8/9 (88.89%) | 8/9 (88.89%) |
| LIBERO-Goal | 9/9 (100%) | 9/9 (100%) |
| LIBERO-Object | 9/9 (100%) | 9/9 (100%) |
| LIBERO-Spatial | 8/9 (88.89%) | 9/9 (100%) |

Task and episode indices below are zero-based.

| Task | Baseline | Joint-current-only |
|---|---:|---:|
| libero_10/task0 | 3/3 (100%) | 3/3 (100%) |
| libero_10/task1 | 2/3 (66.67%) | 2/3 (66.67%) |
| libero_10/task2 | 3/3 (100%) | 3/3 (100%) |
| libero_goal/task0 | 3/3 (100%) | 3/3 (100%) |
| libero_goal/task1 | 3/3 (100%) | 3/3 (100%) |
| libero_goal/task2 | 3/3 (100%) | 3/3 (100%) |
| libero_object/task0 | 3/3 (100%) | 3/3 (100%) |
| libero_object/task1 | 3/3 (100%) | 3/3 (100%) |
| libero_object/task2 | 3/3 (100%) | 3/3 (100%) |
| libero_spatial/task0 | 3/3 (100%) | 3/3 (100%) |
| libero_spatial/task1 | 2/3 (66.67%) | 3/3 (100%) |
| libero_spatial/task2 | 3/3 (100%) | 3/3 (100%) |

## Matched outcomes and actions

Both success: **34**; baseline only: **0**; joint only: **1**; both fail: **1**.

The sole disagreement is `libero_spatial/task1/episode1`: “pick up the black bowl next to the ramekin and place it on the plate.” Baseline reached its 400-control-step limit; joint succeeded after 143 control steps. Both failed `libero_10/task1/episode2`: “put both the cream cheese box and the butter in the basket.”

Normalized action-chunk RMSE over 36 matched **first-planning states**, with identical observation, proprioception, conditioning and action-noise hashes: mean **0.00204827**, median **0.00192816**, p90 **0.00226425**, p95 **0.00243721**, maximum **0.00558016**. Later divergent rollout states are not treated as matched action inputs.

## One-pass timing

Reused verified paired measurements from `pt-gqpwf843`: same H100 for both paths, same checkpoint/source, BF16 compiled, four frozen states, five warmup pairs per state, 30 alternating-order pairs per state (120 samples/path), CUDA synchronization and no measured recompilation.

| Path | Temporal slots | Mean latency |
|---|---:|---:|
| Current-only C_A | 1 | 7.135 ms |
| Joint C_C | 3 | 9.716 ms |

**C_C/C_A = 1.3618; relative overhead = 36.18% (+2.581 ms).**

Scope: prepared Video-DiT transformer prefill core. Excludes VAE/text/preparation, cache copying/export, video output head and Action-DiT; these are not full planning latencies. Historical E12 extra-probe timing was 30.87 ms for an eager helper including transfers, so it is not a matched compiled comparator and does not establish a speedup here. See [timing provenance](TIMING_REUSED.json) and the [historical timing report](../timing_e10_e12_e16_20260922/RESULTS.md).

## Interpretation

The predeclared practical criterion was an absolute success-count gap of at most 1/36 and at most 2/36 discordant pairs. Observed values are **1/36 and 1/36**, so the behavioral sanity check **PASSes**. This small sample does not prove statistical equivalence or superiority; the extra success is not evidence that joint is a better policy. This fresh baseline is 34/36, not a historical E16 result. The earlier strict compiled-numerical audit remains a separate result.

Proceeding to compare KV_future1 with KV_curr(t+16) is recommended, **not yet executed or submitted**. Behavioral preservation does not itself establish that future KV contains useful predictive information.

## Evidence

- [Independent collection verification](COLLECTION_VERIFIED.json): episode hashes, plan counts and recomputed aggregates; per-episode RMSE and the disagreement list were also independently checked.
- [Frozen protocol](PROTOCOL.md) and [matched inputs](MATCHED_INPUTS.json).
- [Raw summary](/data/ckpt/FastWAM/audits/20260925_joint_policy_sanity_v1/SUMMARY.json) and [completion marker](/data/ckpt/FastWAM/audits/20260925_joint_policy_sanity_v1/COLLECTION_COMPLETE.json).
- Raw summary SHA256: `70f15379b205c3b75499432d76ab856803d914d28ef1d19822422da573118c23`.
