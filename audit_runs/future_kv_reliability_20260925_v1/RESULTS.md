# Future-KV reliability audit: final results

**Answer: yes, this frozen E16 cohort shows a substantial association with old-tail reliability.**
The strongest exploratory signal is **layer 19 V relative L2** (zero-based layer index; the 20th block).
Larger distance accompanies larger old-plan residual and a higher chance of a stale tail. The association
survives task demeaning and is highly stable across the four tested noise seeds. It is **not yet a validated
deployment gate**, a safety guarantee, or evidence that the noisy slot is a faithful future prediction.

## Setting and verified coverage

Job `pt-c4qgw3xw` SUCCEEDED on 2026-09-25 at 15:41:43 +08:00; worker runtime 40 min 47 s, zero retries.
One actual H100 80GB HBM3, PyTorch 2.7.1+cu128 / CUDA 12.8. Production BF16 compiled path;
`emulate_precision_casts=False`. The approved mounts and job completion were checked using the cluster-operations workflow.

Offline replay of the historical E16 Full-N10 cohort: **36 episodes, 12 tasks, four suites, 408 planning
states and 372 adjacent E16 transitions**. All three failed episodes are retained; 36 terminal plans
have no successor and are not transitions. These are not the newer September 25 sanity trajectories.
Task/episode IDs are zero-based; each task uses three frozen initial states.
H32 / N10 / shift5 / action seed42; same checkpoint and saved observation, instruction and proprioception.
No environment rerun, classifier training, old extra-probe rerun or video decoding was performed.

For each transition, save native future-slot1 KV at t and joint-path current-slot0 KV at t+16.
Each three-slot prefill is `[current, noise1, noise2]`, first-frame-causal, with current timestep 0
and future timestep 1000. Action-DiT reads current KV only. Four fixed CPU Gaussian seeds (71–74)
control both future slots on each identical stored state. Current KV and action output are exactly
unchanged across these seeds in the recorded checks. The next-current reference uses seed71.

All 30 layers, K and V separately, retain 98 spatial tokens × 3072 channels. **1,860 full lossless BF16
KV bundles** were archived (62.58 GiB tensor payload). Independent collection reread every bundle and
recomputed all distances, original labels, 900 candidate/seed rows, and 10,800 per-task rows.
Measured extraction cost: 1,524 joint prefills / 15,240 Action NFE; three warmup calls add 30 Action NFE.
The offline actions are diagnostics only; labels remain attached to the original executed trajectories.

## Labels and score convention

`K4 = RMSE(old[16:20], new[0:4])`; `full16 = RMSE(old[16:32], new[0:16])`,
over all seven normalized action dimensions, using the unchanged original float32 definition.
**298 reliable / 74 stale**, with the strict threshold K4 < 0.1; prevalence 80.1075% / 19.8925%.

| Residual | Mean | Median | p90 | p95 |
|---|---:|---:|---:|---:|
| K4 RMSE | 0.114965 | 0.043818 | 0.390833 | 0.561706 |
| Full16 RMSE | 0.150155 | 0.051340 | 0.416422 | 0.694739 |

Flatten spatial tokens/channels within each layer: Euclidean L2 (not RMS), relative L2 with
`max(||current_next||, 1e-12)` as denominator, and `1 - cosine(future,current_next)`.
Compute in float64 from the stored BF16 tensors. Mean4 averages four scalar distances, not KV.
Task demeaning subtracts raw within-task means before ranking. For reliable classification use
`score=-distance`; for stale use `score=+distance`. AP is tie-aware average precision.

## Main result

| Signal | K4 rho | Task-demeaned K4 rho | Full16 rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|---:|
| l20/K/l2 | 0.501479 | 0.512477 | 0.455609 | 0.815527 | 0.940661 |
| l20/K/relative_l2 | 0.502236 | 0.511124 | 0.455567 | 0.814711 | 0.940498 |
| l20/K/cosine_distance | 0.510160 | 0.520062 | 0.462899 | 0.817658 | 0.941302 |
| l19/V/l2 | 0.579102 | 0.508855 | 0.535595 | 0.826864 | 0.948954 |
| l19/V/relative_l2 | 0.600929 | 0.537748 | 0.585253 | 0.876791 | 0.964568 |
| l19/V/cosine_distance | 0.561025 | 0.505903 | 0.528245 | 0.839153 | 0.951599 |

The table shows the best layer within each K/V–metric family under the predeclared mean4
task-demeaned K4-rho ordering. The overall winner is selected from **180 candidates** in-sample;
it is not a held-out performance estimate. No seed or score-sign selection was used.
For the winner, task-demeaned full16 rho = **0.575856**; stale AUROC = **0.876791**
and stale AP = **0.589535**. AP reference prevalences are 0.801075 (reliable) and 0.198925 (stale).

## Per-task consistency of the winner

**11/12 positive**, one negative, no undefined K4 correlations. The negative task is Goal/task2,
which has no stale transitions. Single-class AUROC/AP are reported as NA, not fabricated.

| Task | Transitions | Stale | K4 rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|---:|
| libero_10/task0 | 54 | 10 | 0.445855 | 0.859091 | 0.967180 |
| libero_10/task1 | 75 | 20 | 0.657667 | 0.910909 | 0.967887 |
| libero_10/task2 | 68 | 14 | 0.703325 | 0.800265 | 0.944535 |
| libero_goal/task0 | 20 | 1 | 0.515789 | 0.947368 | 0.997368 |
| libero_goal/task1 | 13 | 2 | 0.593407 | 1.000000 | 1.000000 |
| libero_goal/task2 | 13 | 0 | -0.082418 | NA | NA |
| libero_object/task0 | 25 | 3 | 0.220000 | 0.666667 | 0.936575 |
| libero_object/task1 | 21 | 2 | 0.288312 | 0.947368 | 0.994987 |
| libero_object/task2 | 18 | 0 | 0.314757 | NA | NA |
| libero_spatial/task0 | 14 | 6 | 0.384615 | 0.833333 | 0.897159 |
| libero_spatial/task1 | 36 | 14 | 0.654826 | 0.762987 | 0.876064 |
| libero_spatial/task2 | 15 | 2 | 0.207143 | 0.923077 | 0.988588 |

Task effects remain heterogeneous; several tasks have only one or two stale examples.
Long contributes 197/372 transitions, so pooled statistics are not an equally weighted task average.

## Noise-seed stability

| Future seed | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|
| 71 | 0.600302 | 0.538553 | 0.876746 | 0.964731 |
| 72 | 0.597854 | 0.533113 | 0.873798 | 0.963337 |
| 73 | 0.601039 | 0.542734 | 0.878197 | 0.964878 |
| 74 | 0.598145 | 0.529902 | 0.873889 | 0.964097 |
| mean4 | 0.600929 | 0.537748 | 0.876791 | 0.964568 |

**The winning score is stable across the tested seeds.** The same layer/K-or-V/metric wins under
the declared ordering for each individual seed as well as mean4. For this fixed candidate:

- Per-transition score standard deviation: median 0.004343, p95 0.010061.
- Relative standard deviation: median 0.3900%, p95 0.8858%.
- Pairwise individual-seed score-ranking rho: **0.995301–0.996466**.
- Disjoint two-seed averages: **0.997693–0.997975** across all three partitions.
- Each seed vs the mean of the other three: 0.996919–0.997716.

**Averaging modestly improves ranking stability, but does not clearly improve predictive performance.**
Disjoint-half means agree more closely than individual seeds. Mean4 rho/AUROC remain within the
single-seed range; seed73 alone is slightly higher on both metrics. Four seeds do not justify a
universal averaging or deployment claim.

Stability is not uniform across every layer: layer0/V/cosine has a worst pairwise seed rho of
-0.551561 and weak mean4 residual association. Across the 180 candidates, the median of the
worst-pair rho is 0.992350; for disjoint-half means it is 0.996497. Absolute perturbations and
ranking stability are different concepts; the winner is stable, but not every noisy representation is.

## Interpretation and limits

The data support a useful **observational reliability signal at t+16**: agreement with the earlier
future-slot representation predicts agreement between the remaining old action tail and a fresh plan.
Task demeaning, positive within-task directions and seed stability strengthen that interpretation.

They do not establish held-out calibration, a deployment threshold, actual success when executing
the old tail, or improved SR/speed. Transitions are dependent within 36 episodes, and the winner
was selected on the same data. No classifier or closed-loop reuse intervention was tested.
No wrong-pair or fresh-current-drift control was run in this audit, so the association is not shown
to be specific to a predicted future rather than generic state/conditioning change.

Future1 is a noisy sigma1 representation; current-next is a clean current slot. K also retains
different native temporal RoPE positions (1 vs 0). Both K and V may encode changing proprioception
and context through later layers. Therefore this is not a pure visual prediction-error measurement.
The score requires the realized observation at t+16 and cannot be used at t before that observation.

## Artifacts and completion evidence

- [All 180 mean4 layer/K/V/metric rows](ALL_LAYERS.md), including full16, task signs and both classes.
- [All 372 original residual labels and identities](TRANSITIONS.csv).
- [All 900 seed/mean4 metric rows](/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1/metrics.csv) and [all 10,800 per-task rows](/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1/per_task.csv).
- [Seed stability and full summary](/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1/SUMMARY.json); [per-transition scores](/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1/scores.npz).
- [Independent verification](COLLECTION_VERIFIED.json), [recheck implementation](recheck.py), and [protocol](PROTOCOL.md).
- [Raw tensor inventory](/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1/EXTRACTION_COMPLETE.json) points to all full BF16 K/V bundles.
- Raw summary SHA256: `c30ca278518a40428d7eef149ab9dc5ebd059a95e17a462b786ede4400e0c2fe`.

The runtime harness SHA `f893192e...` hashes the MANIFEST.json file; `cd3b91a9...` hashes its
listed file content. Both were verified; the different hash values are not source drift.
Worker completion markers retain `scientific_review_complete=false`; this final report and the
local completion audit supply the interpretation without modifying immutable raw artifacts.

**Audit complete. No classifier training or new GPU submission is authorized or performed by this report.**
