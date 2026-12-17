# FastWAM residual audit and whole-block ACS

**PASS: candidate meets the preregistered offline gates on held-out test.**

This is an offline feasibility/quality-proxy audit, not full BAC or a closed-loop success-rate claim. No training, BUA, submodule caching, new WAM, or simulator rollout was performed.

## Protocol and data separation

12 tasks ×3 episodes ×3 temporal positions are available. Episode rank0 (36 states) is calibration; rank1 (36) is validation; rank2 (36) is final test only after candidate freezing. These are reused historical frozen inputs, not previously unseen data. Early/middle/late denote trajectory position, not contact/grasp labels. All original prompts/observations/proprio/noise are retained.

All runs use BF16/H32/N10/shift5/30 layers with frozen source and checkpoint hashes. Cache is per action chunk; only the plan is shared across inputs. Whole-block means the complete attention/cross-attention/FFN layer residual; it is not BAC submodule granularity.

ACS uses mean calibration cosine matrices and exact dynamic programming per layer. Each layer has exactly the same update count as Fixed. First step is full; all-skipped steps are repaired with minimum-score-loss within-layer swaps preserving budgets. Schedules were sealed before validation collection and are not fitted to validation/test features.

Relative feature L1/L2 errors divide by target residual norm with floor1e-8. Both low-norm cosine vectors score1; one low-norm vector scores0. Absolute errors/norm ratios/low-norm markers are retained. Diagnostics are never timing evidence.

## Eager validation action deviations

| Method | Eligible skip | Mean state RMSE | P90 state RMSE | Max state RMSE | Max abs |
|---|---:|---:|---:|---:|---:|
| fixed | 25% | 0.0344425 | 0.0402548 | 0.0719614 | 0.21875 |
| fixed | 50% | 0.104483 | 0.124881 | 0.292666 | 0.84375 |
| fixed | 75% | 0.125361 | 0.153332 | 0.278078 | 0.84375 |
| global | 25% | 0.00254317 | 0.00334914 | 0.00531718 | 0.03125 |
| global | 50% | 0.00318633 | 0.00422619 | 0.0071429 | 0.03125 |
| global | 75% | 0.0514277 | 0.0767616 | 0.098041 | 0.28125 |
| task | 25% | 0.00256206 | 0.00348611 | 0.0047384 | 0.03125 |
| task | 50% | 0.0038144 | 0.00597247 | 0.0140359 | 0.0625 |
| task | 75% | 0.0580364 | 0.0934652 | 0.112452 | 0.359375 |
| single | 25% | 0.00259247 | 0.00339332 | 0.00531718 | 0.03125 |
| single | 50% | 0.00404842 | 0.00626101 | 0.0161664 | 0.0625 |
| single | 75% | 0.0509462 | 0.0904494 | 0.115501 | 0.375 |

Global uses all36 calibration states; Task uses three per task; Single uses one early state per task. Task/Single plans require known task identity and are only numerical contrasts here, not compiled deployment candidates. 75% is diagnostic only.

Task-specific mean RMSE is lower than Global at these candidate budgets: []. This is a descriptive comparison, not proof that task-specific schedules meet the performance gates.

Per-task and per-phase results, including regressions, are in [error_summary.csv](error_summary.csv); 14-dimension errors are in [per_dimension_errors.csv](per_dimension_errors.csv). No action dimension is assigned a physical unit or semantic meaning without schema evidence.

## Shared-profile evidence

![Calibration residual metrics](plots/residual_heatmap.png)

![Profile variation](plots/profile_stability.png)

[profile_stability.csv](profile_stability.csv) compares each layer/state temporal profile against Global and Task calibration profiles. [schedule_overlap.csv](schedule_overlap.csv) quantifies Global/Task/Single skip-mask overlap, excluding the common full first step. Only one calibration episode per task is available; these diagnostics cannot establish broad task-distribution generalization.

![Fixed masks](plots/fixed_masks.png)

![ACS masks](plots/global_masks.png)

![Layer output deviation](plots/layer_output_deviation.png)

Layer deviations compare the actual cached trajectory with the Full trajectory. They combine local residual mismatch and upstream error propagation; they do not identify a causal FFN error surge.

## Same-allocation timing and execution checks

| Split | Method | Wall mean | Median | P90 | Action mean | vs strong Full | Mean RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| validation | eager_full | 348.102 | 343.585 | 360.929 | 270.041 | 0.281× | 0 |
| validation | compile_graph_full | 97.894 | 97.202 | 101.018 | 34.777 | 1.000× | 0.00353267 |
| validation | compile_graph_fixed_25 | 96.678 | 96.214 | 99.900 | 29.670 | 1.013× | 0.0339428 |
| validation | compile_graph_global_25 | 99.853 | 95.588 | 114.853 | 29.670 | 0.980× | 0.00355341 |
| validation | compile_graph_fixed_50 | 87.669 | 86.514 | 93.060 | 21.460 | 1.117× | 0.103801 |
| validation | compile_graph_global_50 | 86.890 | 86.645 | 89.165 | 19.756 | 1.127× | 0.00372399 |
| test | eager_full | 349.543 | 341.016 | 377.600 | 290.919 | 0.296× | 0 |
| test | compile_graph_full | 103.608 | 102.044 | 108.833 | 37.888 | 1.000× | 0.00363028 |
| test | compile_graph_fixed_50 | 83.483 | 82.638 | 85.951 | 21.425 | 1.241× | 0.0978469 |
| test | compile_graph_global_50 | 81.643 | 81.092 | 84.904 | 19.717 | 1.269× | 0.00398344 |

Times are milliseconds. Each method has36 states ×5 timed repeats after3 warmups/state; Action elapsed uses2 separate coarse repeats. Wall covers full infer_action and CPU action return. Action includes scheduler and Graph live-input copies. VAE/text/video prefill are unchanged. No feature collector is active in measured processes. Setup/capture are excluded from latency.

All compiled methods pass same-schedule Eager checks on all36 states, changed-noise and changed-observation checks; timed repeats equal their own warmup outputs. No recorded graph breaks or compiler counter changes occur during timing. The execution-equivalence gate max_abs≤0.25/RMSE≤0.02 is not a cached-vs-Full quality guarantee.

![Error versus latency](plots/error_latency.png)

## Candidate decision

Predeclared gate: mean action RMSE≤70% of same-budget Fixed, P90 RMSE≤Fixed, and model wall≤90% of same-allocation Compile+Graph Full. Selection uses compiled outputs paired to same-allocation Full Eager. Choose lowest wall, then lowest mean RMSE, then lower budget.

| Budget | RMSE / Fixed | Wall reduction vs Full | RMSE gate | P90 gate | Speed gate | Pass |
|---:|---:|---:|---|---|---|---|
| 25% | 0.1047 | -2.00% | True | True | False | False |
| 50% | 0.0359 | 11.24% | True | True | True | True |

Frozen candidate: `{'method': 'global', 'fraction': 50, 'schedule_sha256': 'fab9a850d3620d881f4482a37a6f09ce55a19d7875ad3cf2dbf3e88875a68092', 'selection_split': 'validation'}`.

Final test gate: `{'passed': True, 'checks': {'mean_rmse_improves_30pct': True, 'p90_rmse_not_worse': True, 'wall_reduces_10pct': True}, 'rmse_ratio': 0.040710944966168006, 'wall_reduction': 0.2120038218809014}`.

No parameter or schedule is retuned from final test results. No-candidate is a completed negative finding, not a reason to silently implement BUA or substitute Task plans.

## Setup and memory

| Split | Method | Setup/warmup s | Capture-setup s | Steady peak allocated GiB | Reserved GiB |
|---|---|---:|---:|---:|---:|
| validation | eager_full | 50.81 | 0.00 | 23.333 | 23.615 |
| validation | compile_graph_full | 96.90 | 83.78 | 23.408 | 23.717 |
| validation | compile_graph_fixed_25 | 350.46 | 338.31 | 23.408 | 23.721 |
| validation | compile_graph_global_25 | 128.86 | 116.82 | 23.408 | 23.719 |
| validation | compile_graph_fixed_50 | 238.71 | 227.49 | 23.408 | 23.719 |
| validation | compile_graph_global_50 | 143.23 | 130.68 | 23.408 | 23.719 |
| test | eager_full | 48.81 | 0.00 | 23.333 | 23.615 |
| test | compile_graph_full | 36.67 | 23.77 | 23.408 | 23.717 |
| test | compile_graph_fixed_50 | 68.45 | 57.44 | 23.408 | 23.719 |
| test | compile_graph_global_50 | 52.46 | 41.27 | 23.408 | 23.719 |

Capture-setup includes buffer cloning, stream warmup/compilation, synchronization and capture; it is not pure CUDA capture time. Compiler metrics overlap this timer. Full metrics and setup peaks are in [runtime_config.json](runtime_config.json). Sequential method processes and one allocation limit causal interpretation of small latency differences.

## Artifacts and reproduction

- [summary.csv](summary.csv), [latency_results.csv](latency_results.csv), [action_latency_results.csv](action_latency_results.csv).
- [numerical_checks.csv](numerical_checks.csv), [execution_checks.json](execution_checks.json), per-method saved actions.
- [residual_metrics.csv](residual_metrics.csv), [layer_deviations.csv](layer_deviations.csv), profile and schedule diagnostics.
- `features/` and `feature_index.json`: BF16 tensors, matrices and per-state checksummed receipts.
- `schedules/`: complete masks, calibration IDs/hashes, repairs and sealed receipt.
- `selection/candidate.json`: frozen decision and validation evidence.
- `SPLITS.json`, `stage_status.json`, `VERIFICATION.json`: coverage, failures and provenance.

Run from a correctly allocated H100 with the recorded image/AFS/environment: `bash worker.sh NEW_ATTEMPT`. Existing attempt names are rejected. For recovery, `bash worker.sh NEW_ATTEMPT --diagnostics-from /absolute/old/attempt` only imports checksummed compatible Full diagnostic states; all performance baselines and comparisons rerun on the new allocation. No automatic submission or retry is performed.

CPU report regeneration: `python analyze.py --enable-residual-acs-audit --attempt-dir ATTEMPT --phase report`. The report is a whole-block ACS adaptation audit, not a reproduction claim for all BAC mechanisms.
