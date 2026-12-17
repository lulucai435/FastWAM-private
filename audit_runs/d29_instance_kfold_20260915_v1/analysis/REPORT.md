# d29 → Nhat: rollout-instance 3-fold consistency audit

## Scope and result

The three mappings converge to **similar, but not identical, compute-allocation rules on the observed d29 support**. Same-score allocations differ by at most one step for 99.27% of observed values. Held-out mean NFE and same-task rollout mean allocations are also similar overall. This is evidence about **instance-level consistency within these 12 tasks**, not cross-task generalization, nominal 90% coverage, action equivalence, or closed-loop success preservation.

Input: existing δ=.01 audit, 550 oracle-visited states, 12 tasks, four suites, three episodes per task. No new feature, predictor, GPU forward, oracle sweep, environment rollout, model change or scheduler change was used. Coverage .90 and minimum prefix support 10 are unchanged deterministic construction parameters, not pass/fail criteria.

## Q1. Do the three mappings have similar shape?

Yes on the observed support: all three are monotone with N1/N2 disabled, similar transitions through N3–N8, and N10 fallback. N9 is enabled as a threshold but receives no allocation because its threshold equals N8's threshold in each fold. I1 has the most visible differences: a later N3→N4 transition, an earlier N5→N6 transition, and a lower upper threshold, which sends one observed high-score state to N10 rather than N8. The three curves and dashed full-reference curve were visually inspected.

| N | θ I0 | θ I1 | θ I2 | Mean enabled | Population std | Range |
|---|---:|---:|---:|---:|---:|---:|
| 1 | disabled | disabled | disabled | — | — | — |
| 2 | disabled | disabled | disabled | — | — | — |
| 3 | .439084 | .463958 | .434604 | .445882 | .012912 | .029354 |
| 4 | .462817 | .465887 | .463221 | .463975 | .001362 | .003070 |
| 5 | .497631 | .482013 | .494363 | .491336 | .006726 | .015618 |
| 6 | .526577 | .523868 | .505798 | .518747 | .009223 | .020779 |
| 7 | .531062 | .548789 | .534856 | .538236 | .007621 | .017727 |
| 8 | .693038 | .667305 | .693038 | .684460 | .012130 | .025732 |
| 9 | .693038 | .667305 | .693038 | .684460 | .012130 | .025732 |
| 10 | +∞ fallback | +∞ fallback | +∞ fallback | — | — | — |

Disabled thresholds are not treated as finite observations for variance calculations. Raw threshold variance matters less than the resulting function agreement. Numeric precision above is for display; exact thresholds, counts and calibration prefix rates are in `threshold_tables.csv` and frozen JSONs.

![Three frozen step mappings and reference](mapping_curves.png)

## Q2. Do folds assign the same or nearby N to the same d29?

On the union of all observed scalar values (550 unique values, equal weighting):

- Exact three-way agreement / spread=0: **53.82%** (296/550).
- Spread≤1: **99.27%** (546/550).
- Spread≥2: **0.73%** (4/550).
- Spread≥3: **0%**; maximum spread 2; mean spread .469 steps.

Thus exact integer equality is moderate, but nearby-step agreement is very high. This comparison evaluates frozen functions on a common grid; it is not held-out label evaluation. All scores happen to be unique, so grid weighting and state weighting coincide here. There is no claim about unseen d29 values outside this support.

| Mapping pair | Mean absolute N difference | Exact agreement | Within 1 step |
|---|---:|---:|---:|
| I0 vs I1 | .378 | 62.91% | 99.27% |
| I0 vs I2 | .147 | 85.27% | 100% |
| I1 vs I2 | .413 | 59.27% | 99.45% |
| I0 vs full_reference | .045 | 95.45% | 100% |
| I1 vs full_reference | .340 | 66.18% | 99.82% |
| I2 vs full_reference | .109 | 89.09% | 100% |

The full-reference mapping uses all 36 episodes **only as a consistency reference**, never as a held-out method.

## Q3. Does held-out mean NFE remain similar across instances?

Yes at the fold aggregate level: mean Nhat ranges from 6.146 to 6.465, a spread of .318 steps. Histograms are not identical: I1 concentrates more allocations at N6, whereas I0/I2 concentrate more at N8. Similar means do not imply identical compute distributions.

| Fold | Calibration / test episodes | Test states | Mean Nhat | Median | P25 / P75 | Min / max | Theoretical NFE reduction |
|---|---|---:|---:|---:|---|---|---:|
| I0 | 24 / 12 | 175 | 6.309 | 6 | 5 / 8 | 3 / 8 | 36.91% |
| I1 | 24 / 12 | 205 | 6.146 | 6 | 6 / 8 | 3 / 10 | 38.54% |
| I2 | 24 / 12 | 170 | 6.465 | 7 | 5 / 8 | 3 / 8 | 35.35% |

| Fold | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N9 | N10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 0 | 0 | 15 | 14 | 37 | 25 | 4 | 80 | 0 | 0 |
| I1 | 0 | 0 | 35 | 1 | 10 | 75 | 23 | 60 | 0 | 1 |
| I2 | 0 | 0 | 6 | 23 | 27 | 17 | 24 | 73 | 0 | 0 |

Each state is held out exactly once, so the combined 550-state OOF summary has no repeated-fold pooling: mean Nhat 6.296, median 6, P25/P75 5/8, min/max 3/10, theoretical reduction 37.04%. The equal-episode mean is 6.492. Across the 36 episode means, median is 6.395, P25/P75 5.878/7.206, population std .934 and range 4.250–8.091. This overall spread includes genuine differences between tasks and is not itself within-task inconsistency. All 36 episode rows, score means, N* means and histograms are in `per_episode_metrics.csv`.

![Held-out compute distribution](nhat_distribution_by_fold.png)

## Q4. Within a task, do its three instances receive similar compute?

Generally yes, with a few larger differences. Task-macro mean of the within-task population standard deviation of three rollout means is **.230 steps**; task-macro mean range is **.538**; maximum range is **1.325** on LIBERO-Goal/task0. That task's episode state counts are 12/40/13 and its mean d29 values are .4594/.4830/.4609, so its elevated instance1 allocation coincides with a shifted score distribution and different sampled trajectory length. This does not establish a causal attribution.

| Task | Instance0 mean Nhat | Instance1 | Instance2 | Std of 3 means | Range |
|---|---:|---:|---:|---:|---:|
| LIBERO-10/task0 | 6.314 | 5.920 | 6.000 | .170 | .394 |
| LIBERO-10/task1 | 6.304 | 6.240 | 6.889 | .292 | .649 |
| LIBERO-10/task2 | 6.130 | 5.552 | 6.476 | .381 | .924 |
| LIBERO-Goal/task0 | 4.250 | 5.575 | 4.462 | .581 | 1.325 |
| LIBERO-Goal/task1 | 7.111 | 7.222 | 7.750 | .279 | .639 |
| LIBERO-Goal/task2 | 7.125 | 7.375 | 6.800 | .235 | .575 |
| LIBERO-Object/task0 | 5.429 | 5.357 | 5.786 | .187 | .429 |
| LIBERO-Object/task1 | 5.750 | 5.583 | 6.000 | .171 | .417 |
| LIBERO-Object/task2 | 6.545 | 5.909 | 6.167 | .261 | .636 |
| LIBERO-Spatial/task0 | 8.000 | 8.091 | 8.000 | .043 | .091 |
| LIBERO-Spatial/task1 | 7.182 | 7.273 | 7.455 | .113 | .273 |
| LIBERO-Spatial/task2 | 7.300 | 7.200 | 7.200 | .047 | .100 |

These are three separately held-out predictions, one mapping per episode instance. The differences combine mapping variability and actual rollout score/state distributions; they are not predictions on identical trajectories.

![Same-task rollout mean allocations](per_task_instance_mean_nhat.png)

## Q5. Does Nhat retain positive historical difficulty ordering?

Yes in the secondary correlation analysis. OOF global Spearman rho(d29,N*)=.518 and rho(Nhat,N*)=.511; task-macro values are .425/.447 across 12 defined tasks. All 12 task-level OOF Nhat correlations are positive, although LIBERO-Goal/task0 is weak (.084). These are current 550-state measurements, not the older 295-state scalar rho≈.618.

| Scope | Global rho(d29,N*) | Global rho(Nhat,N*) | Task-macro rho(d29,N*) | Task-macro rho(Nhat,N*) | Defined tasks (d29/Nhat) |
|---|---:|---:|---:|---:|---|
| I0 | .481 | .510 | .455 | .522 | 12 / 11 |
| I1 | .582 | .552 | .383 | .423 | 12 / 12 |
| I2 | .510 | .500 | .453 | .496 | 12 / 11 |
| All OOF | .518 | .511 | .425 | .447 | 12 / 12 |

Constant-input correlations are recorded as undefined, not zero, and excluded from the corresponding task-macro mean with denominator reported. Allocation difference Nhat−N* is secondary: OOF mean +1.424, median +2, MAE 2.031, exact agreement 13.45%. Complete signed difference histograms and under/over rates are retained in metric CSVs; they are not the consistency pass/fail criterion.

## Q6. Are inconsistencies localized or widespread?

Large mapping differences are rare and occur in narrow score regions: three values around d29=.4632–.4640 at a low-N transition and one value at d29=.693038 at I1's upper fallback. The four affected states belong to four tasks (LIBERO-10/task0 and task2, Object/task1, Spatial/task0); there is no single task explaining all four. One-step mapping differences, in contrast, occur in all 12 tasks and cover 250/550 values. Therefore the observed pattern is **widespread small transition shifts, not widespread multi-step instability**. The largest within-task rollout-mean differences are Goal/task0 and 10/task2; most task ranges are below .65 steps. `mapping_disagreement_by_episode.csv` records localization without assuming causality.

## Splits, construction and verification

- Episode IDs literally equal instances 0/1/2 for each task. I0/I1/I2 hold out the named instance and calibrate on the other two instances for all 12 tasks. Every task has 2 calibration episodes and 1 test episode per fold.
- Existing `fit_table` and `allocate` are reused unchanged. Their source SHA matches the previous frozen calibration audit exactly. Thresholds are largest complete tied-score prefixes satisfying the old construction criterion, with minimum support 10 and inclusive acceptance. No held-out threshold repairs or arbitrary consistency pass/fail threshold were introduced.
- All three fold maps and label-blind prediction files are saved before held-out-label evaluation. The full-reference map is constructed only afterward. `PREDICTIONS_FROZEN.json` records file hashes; source control flow was inspected, rather than relying on that marker alone.
- Independent verifier confirms 36 unique held-out episodes, 550 unique OOF states, all episode and state isolation, calibration-only refits of three fold maps and the reference, and exact reproduction of all predictions. It independently recomputes every saved metric summary, threshold stability, mapping agreement, pairwise metrics, correlations (using independently computed tied ranks), episode statistics, task consistency and localization.
- Three figures were visually inspected. Focused tests: 11 passed, including unchanged-rule tests plus grouping/calibration-only/freeze and independent statistics tests.
- Only offline analysis scripts and tests were added; no policy inference code was executed or modified.

## Reproducible provenance and commands

Base/current HEAD commit: `7faa71108368fbb3b6885649f112af607427a2d4`. New uncommitted analysis code and reused builder have exact SHA256 values in `PROVENANCE.json`, along with the original source manifest, input CSV/inventory hashes and resolved command. This records actual code content instead of pretending the base commit contains the new scripts.

Authoritative input: `/data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/raw`.
New analysis root: `/data/code/FastWAM/audit_runs/d29_instance_kfold_20260915_v1/analysis` (a separate durable workspace directory; original audit remains read-only).

```bash
python experiments/libero/audit_d29_instance_consistency.py --raw /data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/raw --output /data/code/FastWAM/audit_runs/d29_instance_kfold_20260915_v1/analysis --source-commit 7faa71108368fbb3b6885649f112af607427a2d4
python experiments/libero/verify_d29_instance_consistency.py --raw /data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/raw --analysis /data/code/FastWAM/audit_runs/d29_instance_kfold_20260915_v1/analysis
pytest -q tests/test_d29_instance_consistency.py tests/test_token_dispersion_calibration.py
```

The analyzer refuses to overwrite a populated output directory; reruns must use a new analysis root. No arbitrary feature/parameter/threshold searches were performed.

## Artifact index

[Splits](splits.json), [exact threshold tables](threshold_tables.csv), [threshold stability](threshold_stability.csv), [I0 mapping](I0_mapping.json), [I1 mapping](I1_mapping.json), [I2 mapping](I2_mapping.json), [full reference only](full_reference_mapping.json), [held-out predictions](heldout_predictions.csv), [fold metrics](fold_metrics.csv), [all 36 episodes](per_episode_metrics.csv), [same-task instance comparison](per_task_instance_consistency.csv), [common-grid allocations](mapping_agreement.csv), [pairwise agreement](mapping_pairwise_metrics.csv), [secondary correlations](correlation_summary.csv), [per-task correlations](per_task_correlations.csv), [summary](SUMMARY.json), [provenance](PROVENANCE.json), [verification](VERIFICATION.json).

The conclusion is limited to this checkpoint, noise regime, oracle-visited trajectory distribution and three available instances per task. It does not establish consistency on unseen tasks or closed-loop dynamic-N behavior.
