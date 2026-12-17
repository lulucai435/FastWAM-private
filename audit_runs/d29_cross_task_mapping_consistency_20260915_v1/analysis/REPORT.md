# Cross-task d29 → Nhat mapping consistency

## Conclusion / Q1

**4cal_A/B/C do not produce approximately the same absolute allocation function across this observed score population.** A and B are relatively close, but C is substantially more conservative over the middle/high-score region. The differences are in the frozen mappings themselves, not merely different held-out task populations or under-allocation statistics.

All six previous 90%-parameter maps were loaded exactly, without refitting or tuning. Each map was evaluated on the identical union of 550 observed unique d29 values. The primary comparison uses only scores and identity metadata, not historical N* labels. This is CPU-only analysis of existing artifacts: no Action-DiT inference, GPU job, oracle sweep, rollout, predictor training, mapping construction change, model change or scheduler change.

## Q2. Same d29: how often do allocations agree?

| Three-way mapping comparison | 4-task maps | 8-task maps |
|---|---:|---:|
| Exactly the same / spread=0 | **5.27%** (29/550) | 9.27% (51/550) |
| Spread≤1 | **40.91%** (225/550) | 66.91% (368/550) |
| Spread≥2 | **59.09%** (325/550) | 33.09% (182/550) |
| Spread≥3 | **31.64%** (174/550) | 0% |
| Mean spread | 1.864 steps | 1.238 steps |
| Median spread | 2 steps | 1 step |
| Maximum spread | 4 steps | 2 steps |

Four-task spread histogram for 0/1/2/3/4 is 29/196/151/169/5. Eight-task spread histogram for 0/1/2 is 51/317/182. All 550 scores are unique, so common-grid equal weighting and observed-state weighting coincide. These percentages describe the observed support, not extrapolation outside it.

| Pair | Mean absolute difference | Median absolute difference | Exact | Within 1 | Within 2 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| A vs B | .567 | 1 | 46.55% | 96.73% | 100% | 2 |
| A vs C | 1.795 | 2 | 9.45% | 43.64% | 68.36% | 4 |
| B vs C | 1.365 | 1 | 17.09% | 60.73% | 85.64% | 3 |
| g0 vs g1 | .611 | 1 | 38.91% | 100% | 100% | 1 |
| g0 vs g2 | 1.222 | 1 | 10.91% | 66.91% | 100% | 2 |
| g1 vs g2 | .644 | 0 | 51.27% | 84.36% | 100% | 2 |

Here A/B/C are `4cal_A/B/C`; g0/g1/g2 are `8cal_hold0/1/2`. Exact agreement is not high even for some nearby-step pairs; integer transition shifts can change many allocations by one step. Multi-step differences involving C are the main four-task issue.

## Q3. Common-population compute budgets

| Mapping | Mean Nhat | Median | P25/P75 | Min/max | Theoretical Action-DiT NFE reduction |
|---|---:|---:|---|---|---:|
| 4cal_A | **5.769** | 5 | 5 / 7 | 4 / 8 | 42.31% |
| 4cal_B | **5.918** | 6 | 5 / 7.75 | 3 / 10 | 40.82% |
| 4cal_C | **7.276** | 8 | 6 / 9 | 3 / 10 | 27.24% |
| 8cal_hold0 | 6.735 | 7 | 6 / 9 | 3 / 10 | 32.65% |
| 8cal_hold1 | 6.415 | 7 | 5 / 8 | 3 / 9 | 35.85% |
| 8cal_hold2 | 5.771 | 6 | 5 / 7 | 3 / 8 | 42.29% |

Four-task mean budgets range by **1.507 steps**, and theoretical reductions by 15.07 percentage points. Eight-task budgets still range by **.964 steps**. These are all-map evaluations on the same 550 values, **not the earlier distinct held-out distributions**. Similar average budgets of A/B also do not imply identical allocation curves.

| Mapping | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N9 | N10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 0 | 0 | 82 | 222 | 86 | 61 | 99 | 0 | 0 |
| B | 0 | 0 | 97 | 3 | 64 | 214 | 34 | 135 | 0 | 3 |
| C | 0 | 0 | 59 | 43 | 29 | 24 | 61 | 83 | 237 | 14 |
| g0 | 0 | 0 | 92 | 18 | 21 | 86 | 82 | 101 | 147 | 3 |
| g1 | 0 | 0 | 30 | 62 | 122 | 43 | 51 | 213 | 29 | 0 |
| g2 | 0 | 0 | 36 | 59 | 169 | 123 | 57 | 106 | 0 | 0 |

Quantiles use linear interpolation; the 7.75 quartile is therefore valid even though allocations are integers. NFE reductions are theoretical, not measured wall-clock improvements.

## Threshold comparison and visual inspection

| N | θ A | θ B | θ C | Mean enabled | Population std | Range enabled |
|---|---:|---:|---:|---:|---:|---:|
| 1 | disabled | disabled | disabled | — | — | — |
| 2 | disabled | disabled | disabled | — | — | — |
| 3 | disabled | .464247 | .448325 | .456286 | .007961 | .015923 |
| 4 | .457193 | .465381 | .466448 | .463007 | .004135 | .009255 |
| 5 | .526758 | .487539 | .476552 | .496950 | .021550 | .050206 |
| 6 | .559261 | .555070 | .486960 | .533763 | .033139 | .072301 |
| 7 | .585159 | .567730 | .495296 | .549395 | .038910 | .089862 |
| 8 | .693038 | .661195 | .524636 | .626290 | .073046 | .168402 |
| 9 | .693038 | .661195 | .631513 | .661915 | .025123 | .061525 |
| 10 | +∞ fallback | +∞ fallback | +∞ fallback | — | — | — |

The N3 summary uses only two enabled thresholds and must not be interpreted as three-fold stability. Disabled values are not assigned numeric zero. N8/N9 are tied in A and B, so smallest-inclusive-N allocation makes N9 unused there. In g2 the same tie also leaves N9 unused. N10 remains a guaranteed fallback in every map, regardless of whether this observed population reaches it. Exact full-precision values/statuses are in the two threshold stability CSVs and original-map copies.

All three figures were visually inspected. The four-task curves show sustained separation, not just isolated boundary noise: C progresses to N7/N8/N9 much earlier in score than A/B. At sufficiently low scores C can allocate less than A, so it is not pointwise more conservative everywhere. The eight-task curves narrow the gap but still separate over broad middle-score ranges.

![Four-task existing maps](mapping_curves_4cal.png)
![Eight-task existing maps](mapping_curves_8cal.png)
![Mapping spread over observed scores](mapping_spread_by_d29.png)

## Q4. Disagreement localization

Among sorted observed values, four-task spread≥2 occurs in three contiguous observed spans:

| Observed score span | Values with spread≥2 |
|---|---:|
| .459866–.464247 | 15 |
| **.487002–.585159** | **296** |
| .633361–.693038 | 14 |

The middle span alone contains 53.82% of all observed values. These are endpoints of observed grid values, not claims about the probability density or every unobserved value between them. The figures show broad function separation in that region.

| Task | Values | Exact | Spread≤1 | Spread≥2 | Mean spread | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| LIBERO-10/task0 | 85 | 3.53% | 30.59% | 69.41% | 2.059 | 4 |
| LIBERO-10/task1 | 75 | 4.00% | 38.67% | 61.33% | 1.973 | 4 |
| LIBERO-10/task2 | 73 | 5.48% | 41.10% | 58.90% | 1.945 | 3 |
| LIBERO-Goal/task0 | 65 | 15.38% | 43.08% | 56.92% | 1.462 | 3 |
| LIBERO-Goal/task1 | 26 | 0% | 26.92% | 73.08% | 2.269 | 3 |
| LIBERO-Goal/task2 | 26 | 3.85% | 42.31% | 57.69% | 1.962 | 3 |
| LIBERO-Object/task0 | 42 | 2.38% | 54.76% | 45.24% | 1.643 | 3 |
| LIBERO-Object/task1 | 35 | 14.29% | 54.29% | 45.71% | 1.543 | 3 |
| LIBERO-Object/task2 | 34 | 5.88% | 50.00% | 50.00% | 1.706 | 4 |
| LIBERO-Spatial/task0 | 26 | 0% | 46.15% | 53.85% | 1.654 | 3 |
| LIBERO-Spatial/task1 | 33 | 0% | 39.39% | 60.61% | 1.939 | 3 |
| LIBERO-Spatial/task2 | 30 | 0% | 33.33% | 66.67% | 2.233 | 4 |

Large disagreement occurs in **all 12 tasks**, with task-level spread≥2 fractions 45.24%–73.08%. Thus it is not driven solely by one held-out task or a few rare episodes. Choice C drives much of the separation between maps, but the affected score values appear across the task population. This localization is descriptive, not a causal attribution. Per-state identity, all three allocations and spread are saved; eight-task localization is also saved and has some spread≥2 in all 12 tasks.

## Q5. Do eight calibration tasks materially stabilize the mapping?

**Yes descriptively, but not enough to make it invariant.** Mean spread falls from 1.864 to 1.238 (about one-third lower), spread≥2 falls by 26.00 percentage points, and spread≥3 disappears. The average of the three pairwise MAEs falls from 1.242 to .825. Common-population mean-budget range drops from 1.507 to .964 steps. Nevertheless, one-third of observed values still receive a two-step spread, and the mean compute budget remains subset-dependent.

The eight-task subsets overlap by four tasks whereas the four-task subsets are disjoint. Their improved consistency therefore combines larger calibration size with more shared calibration information; this audit does not isolate a causal effect of doubling task count. These are the pre-existing deterministic balanced subsets, not an arbitrary subset search.

## Secondary historical N* sanity check

Only after primary artifacts were completed, labels were joined for descriptive correlations on the same full population. This is **not held-out prediction evaluation**: each map was originally calibrated on a subset of these states.

| Score / frozen mapping | Spearman with historical N* |
|---|---:|
| d29 | .518 |
| A | .518 |
| B | .494 |
| C | .532 |
| g0 | .527 |
| g1 | .530 |
| g2 | .521 |

The positive ordering persists even though the absolute allocation scales differ. Positive correlation alone does not demonstrate a reusable global d29→N rule. Under-allocation, exact-N* prediction and nominal 90% coverage are not this audit's success criterion.

## Q6. Is the small-set profiling → reusable global map story plausible?

**Not supported for the current absolute N*-calibrated mapping.** This gate shows substantial task-subset dependence on the same scores: most four-task values differ by ≥2 NFE, nearly a third by ≥3, and average budgets differ by 1.507 NFE. Strong within-task cross-instance consistency does not remove this cross-task-subset instability. A/B being close is encouraging but does not justify selecting them post hoc while ignoring C.

Under the requested interpretation gate, Route A should not be relied on as an approximately invariant global allocator from a small task calibration set. Route B—using d29 for relative difficulty/direct budget allocation without requiring oracle N* calibration—is the appropriate direction for a **separate** study. No Route-B method, feature combination or budget rule was designed or implemented here. No global map was selected or deployed and no closed-loop job was run. These results neither prove unseen-task success loss nor establish success preservation.

## Provenance, commands and verification

Input root: `/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1`.
New durable analysis root: `/data/code/FastWAM/audit_runs/d29_cross_task_mapping_consistency_20260915_v1/analysis`.
Base/current HEAD commit: `7faa71108368fbb3b6885649f112af607427a2d4`.

`PROVENANCE.json` records exact source paths and SHA256 values for the new uncommitted analyzer/verifier and unchanged original allocation module, the original audit source manifest, all six original frozen-map paths and input hashes, and the resolved command. `frozen_mapping_copies.json` contains the exact original payloads including their existing checksums; the verifier compares these against the originals, not merely reconstructed reports.

```bash
python experiments/libero/audit_d29_cross_task_mapping.py --source-root /data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1 --output /data/code/FastWAM/audit_runs/d29_cross_task_mapping_consistency_20260915_v1/analysis --source-commit 7faa71108368fbb3b6885649f112af607427a2d4
python experiments/libero/verify_d29_cross_task_mapping.py --source-root /data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1 --analysis /data/code/FastWAM/audit_runs/d29_cross_task_mapping_consistency_20260915_v1/analysis
pytest -q tests/test_d29_cross_task_mapping.py tests/test_d29_instance_consistency.py tests/test_token_dispersion_calibration.py
```

The analyzer refuses to overwrite populated output directories and refuses any output under the original audit root. No source audit files are opened for writing. Input SHA256 values before and after analysis match and were independently rechecked. Existing mapping checksums and payloads match exactly; no fitting or tuning function is called. Primary code is label-free, and its outputs/plots are completed before N* joins; a saved stage marker alone was not taken as proof of that control flow.

Independent verification covers six exact original maps, the common population for every mapping, all six pairwise comparisons, both three-way summaries, all six compute distributions/histograms, both threshold stability tables, all 24 task-localization summaries and all seven secondary correlations. Disabled/tied thresholds and inclusive endpoints/N10 fallback were tested. Three figures were inspected; focused tests: 14 passed. See `VERIFICATION.json`.

## Artifact index

[4cal common-grid predictions](common_grid_predictions_4cal.csv), [4cal agreement](mapping_agreement_4cal.csv), [4cal pairs](mapping_pairwise_4cal.csv), [4cal thresholds](threshold_stability_4cal.csv), [4cal task localization](per_task_disagreement_4cal.csv).

[8cal common-grid predictions](common_grid_predictions_8cal.csv), [8cal agreement](mapping_agreement_8cal.csv), [8cal pairs](mapping_pairwise_8cal.csv), [8cal thresholds](threshold_stability_8cal.csv), [8cal task localization](per_task_disagreement_8cal.csv).

[Common-population compute metrics](summary_metrics.csv), [secondary correlations only](secondary_nstar_correlations.csv), [exact original map copies](frozen_mapping_copies.json), [provenance](PROVENANCE.json), [verification](VERIFICATION.json), [input hashes unchanged](INPUTS_UNCHANGED.json).

Limitations: one checkpoint/noise regime, 12 selected tasks, three existing episodes per task, and the empirical oracle-visited score support. The findings characterize these calibration subsets, not every possible subset or deployed unseen-task behavior. No arbitrary numerical pass/fail cutoff was introduced.
