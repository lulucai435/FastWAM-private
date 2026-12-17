# Experiment B: E16 Future-residual Prior Reliability — Full Results

`pt-zoi68f2m` **SUCCEEDED at 2026-09-19 23:24:01 +08:00**, with a runtime of 32 minutes 02 seconds and zero retries.
CPU recomputation of all raw plans, latents, CSVs, statistics, and controls passed; all three plots were inspected. Report prepared: 2026-09-20.

## Conclusion

**This observational E16 dataset supports the hypothesis that the one-shot future residual carries state-dependent information about previous-action tail reliability.
The association cannot be explained solely by the tested task-identity, simple observation-change, or probe-noise controls. This is not yet a deployable reliability detector.**

For the primary metric R_l2, pooled Spearman rho is **0.470561**, task-demeaned rho is **0.400126**,
and reliable-class AUROC/AP are **0.748277**/**0.907474**. The descriptive partial rank correlation controlling for task and corresponding drift is **0.386023**.
After actually mismatching futures, mean rho drops to **0.055044** globally and **-0.048732** within tasks.
Rank correlations between individual seeds and the four-seed mean are **0.995537–0.996870**.

The full dataset provides stronger support for the original hypothesis than the single-episode pilot; the pilot finding that “R classifies reliability less well than drift” should not be retained as the full-dataset conclusion.
However, the signal does not work uniformly across tasks: the primary correlation is positive in 10/12 tasks, with both negative values in libero_goal.
There is no independent held-out evaluation or closed-loop intervention test, so these results do not establish adaptive safety, improved success rates, or speedup.
**The authorized E16 version of the Experiment B audit is complete; adaptive prior/sigma/N was not implemented.**

## Data and Protocol

4 suites × task0/1/2 × fixed initial state0/1/2: **12 tasks and 36 episodes**, with 33 successes and 3 episodes reaching max_steps.
All failures were retained, with no replacement sampling to obtain successes; the pilot was not duplicated in the full dataset.
There are **408 plans, 372 consecutive transitions, and 1,488 four-seed residual rows**; each transition contributes only once to the primary analysis.

Full Fast-WAM's H32/N10/shift5/seed42/compiled action generation, gripper behavior, 30-step initialization wait, and no-ensemble setting were preserved.
**The authorized replanning interval was E16, not E10 as in the earlier experiment.** The earlier 545 transitions were not pooled with these data, and old and new success rates are not directly compared.

- K4 RMSE in normalized action space: mean 0.114965476, median 0.043817878; full16 mean 0.150155001.
- Fixed threshold e_K4<0.1: 298 reliable and 74 stale transitions; reliable fraction 80.1075%.
- 6,295 actual control actions, excluding initialization waits.
- Normal Action-DiT NFE: 4,080; additional Video-DiT NFE: 1,632; additional Action/prefill/text embedding calls: all 0.
- The 36 terminal plans have no subsequent planning event and are not transitions; their 144 probes are still included in actual cost.
- The 372 realized-clip VAE encodes are not counted as DiT NFE. M4 averages four **scalar distances**, not the predicted latents before computing a distance.

Both nvidia-smi and torch confirmed the actual worker hardware: one H100 80GB HBM3, with torch2.7.1+cu128 / CUDA12.8.
The job used one SPOT worker in the original pool. All three stages exited with code 0: collection 1641.38 seconds, causal-VAE GT 103.95 seconds, and analysis 33.97 seconds.
Actual hardware, immutable provenance, and final artifacts were verified under `loop-cluster-operations`; there were no automatic retries or additional billable jobs.

## Original Experiment A Input Audit and Exact Implementation

The earlier 37 episodes / 582 plans / 545 E10 transitions contain complete endpoint RGB, proprioception, instructions, and actions; recomputation of the original K4 labels gave a difference of 0.
However, training samples one frame every 4 actions, and the causal VAE compresses every 4 subsequent frames into one future slot: the slot1 endpoint is +16, not +10.
The old logs lack lossless intermediate frames; lossy MP4s with text overlays were not used as substitutes for training inputs. A separate E16 dataset was therefore collected as authorized, without fabricating E10 GT.
Evidence: [original input audit](../future_prior_feasibility_20260919/input_audit.json) and [complete input/alignment notes](../../docs/FUTURE_PRIOR_FEASIBILITY.md).

All paths below belong to the same frozen 204-file source snapshot:

1. [scheduler_continuous.py](../future_prior_e16_pilot_20260919_v1/source/src/fastwam/models/wan22/schedulers/scheduler_continuous.py):
   `add_noise/training_target` defines sigma=t/1000, x=(1-sigma)z+sigma·epsilon, and velocity=epsilon-z.
   Thus, one-shot reconstruction at sigma1 is z_hat=epsilon-v_hat, using the actual BF16 input noise and float32 subtraction.
2. [FastWAM.infer_action](../future_prior_e16_pilot_20260919_v1/source/src/fastwam/models/wan22/fastwam.py):
   `return_video_probe_cache=True` clones existing per-layer Video K/V, context/mask, and observation latent after normal action sampling, without additional prefill.
3. [probe_native_future_slot](../future_prior_e16_pilot_20260919_v1/source/experiments/libero/future_prior_probe.py):
   Uses the native slot1 position, sigma1/t1000, and 98 future queries; each layer concatenates 98 observation and 98 future K/V entries, across 30 layers and one video-head call.
   Text context is reused, with no Action-expert call. CPU Gaussian seeds0..3 are fixed.
4. [collect_four_probes / FuturePriorEpisodeRecorder](../future_prior_e16_pilot_20260919_v1/source/experiments/libero/future_prior_collection.py):
   Records per-plan hook measurements, verifies unchanged RNG state and execution of the original action prefix, and saves raw uint8 frames from both cameras at [0,4,8,12,16].
   In the same file, `training_video_tensor/encode_realized_future` uses the training float ToTensor/Resize pipeline, horizontal concatenation, and normalization to [-1,1].
   It causally VAE-encodes the 5 realized frames and selects `[:, :, 1:2]`, with shape [1,48,1,14,28]; it does not encode the isolated +16 frame.
5. [collect_residuals](../future_prior_e16_pilot_20260919_v1/source/experiments/libero/build_future_prior_residuals.py):
   Verifies an env_step difference of 16 and equality between the previous plan's final frame and the next plan's first frame.
   K4 compares previous actions [16:20] with new actions [0:4]; full overlap compares [16:32] with [0:16].
   RMSE is computed in normalized action space, without further division by chunk magnitude.

The earlier [v2 real-GPU verification](../future_prior_probe_20260919_v2/RESULTS.md) covered cache/conditioning lifetime, calls/RNG, and reproduction of original actions in the same mode.
For this run, all 408 plan traces, fixed noise, proper-N10 schedules, and executed prefixes were read and verified again.
Predicted RGB was not decoded; rollout MP4s contain only actual environment recordings.

## Main Results and Controls

All three metrics are reported without post hoc selection: R_l2=||pred-GT||/sqrt(D), R_cos=1-cos(pred,GT), and R_rel=||pred-GT||/(||GT||+1e-8).
Reliability classification uses the fixed score=-R; drift likewise uses -drift. AP is non-interpolated average precision.

| Signal | pooled rho | task-demeaned rho | reliable AUROC | reliable AP |
| --- | ---: | ---: | ---: | ---: |
| R_l2 | 0.470561 | 0.400126 | 0.748277 | 0.907474 |
| R_cos | 0.480169 | 0.435412 | 0.756893 | 0.912653 |
| R_rel | 0.480445 | 0.414642 | 0.758072 | 0.912867 |
| drift_l2 | -0.231774 | -0.195321 | 0.410484 | 0.758221 |
| drift_cos | -0.212141 | -0.165671 | 0.431389 | 0.770557 |
| drift_rel | -0.216429 | -0.201633 | 0.421594 | 0.767939 |

AP must be interpreted against the positive-class fraction of 0.801075. Negative drift correlation does not imply an absence of information: its MI also exceeds shuffled references.
Even as a purely algebraic L2 direction check, 1-AUROC=0.589516 remains below R's 0.748277; no score direction or threshold was changed on this basis.
Drift uses the static image latent cached during normal inference, whereas future GT uses the training clip preprocessing pipeline; this does not exhaust all visual-change baselines.
Task demeaning subtracts each task's mean in the original metric space before ranking; partial rank correlation is only a descriptive projection, not a reliability classifier.
The three R metrics have full16 rho values of 0.404944/0.415599/0.412987; partial rank correlations controlling for task and corresponding drift are 0.386023/0.389694/0.386974.

### Within-task Performance

| task | n | stale count | rho L2 | rho cos | rho rel | L2 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| libero_10/task0 | 54 | 10 | 0.339432 | 0.382885 | 0.379302 | 0.711364 |
| libero_10/task1 | 75 | 20 | 0.624353 | 0.649246 | 0.658663 | 0.859091 |
| libero_10/task2 | 68 | 14 | 0.535787 | 0.507768 | 0.517578 | 0.777778 |
| libero_goal/task0 | 20 | 1 | -0.076692 | -0.096241 | -0.096241 | 0.000000 |
| libero_goal/task1 | 13 | 2 | 0.164835 | 0.170330 | 0.159341 | 0.227273 |
| libero_goal/task2 | 13 | 0 | -0.571429 | -0.483516 | -0.483516 | NA |
| libero_object/task0 | 25 | 3 | 0.246923 | 0.317692 | 0.317692 | 0.560606 |
| libero_object/task1 | 21 | 2 | 0.119481 | 0.192208 | 0.177922 | 0.815789 |
| libero_object/task2 | 18 | 0 | 0.333333 | 0.374613 | 0.356037 | NA |
| libero_spatial/task0 | 14 | 6 | 0.340659 | 0.327473 | 0.301099 | 0.750000 |
| libero_spatial/task1 | 36 | 14 | 0.596139 | 0.597169 | 0.581725 | 0.720779 |
| libero_spatial/task2 | 15 | 2 | 0.250000 | 0.289286 | 0.296429 | 0.538462 |

NA denotes a single-class task, for which AUC/AP values are not fabricated. Some libero_goal tasks have only 1–2 stale transitions, making classification estimates unstable.
libero_10 contributes 197/372=52.96% of transitions; pooled results are not an equally weighted task average, and adjacent transitions are dependent.
The 3 failed episodes contribute 110 transitions and were not excluded. Episode identity was not separately controlled for, and no success/failure-stratified generalization evaluation was performed.

### MI, Actual Future Mismatch, and Seed Stability

MI uses a fixed 8 quantile bins, 128 global label shuffles, and 128 within-task label shuffles, in nats, without parameter tuning.

| Signal | MI | global shuffle mean / q95 | within-task shuffle mean / q95 |
| --- | ---: | --- | --- |
| R_l2 | 0.185409 | 0.068556 / 0.091038 | 0.080456 / 0.111027 |
| R_cos | 0.177863 | 0.067340 / 0.089164 | 0.081455 / 0.108204 |
| R_rel | 0.183636 | 0.067103 / 0.088340 | 0.081388 / 0.107802 |
| drift_l2 | 0.162125 | 0.069991 / 0.095217 | 0.088913 / 0.115904 |
| drift_cos | 0.151917 | 0.068818 / 0.094618 | 0.082716 / 0.108464 |
| drift_rel | 0.152549 | 0.068978 / 0.098212 | 0.082484 / 0.110233 |

All three R metrics exceed their corresponding shuffled q95 values, but these are descriptive references, not iid significance p-values.
Actual future mismatch uses 32 global and 32 within-task bijective derangements, with i≠j; d(pred_i,GT_j) is actually recomputed, while e_i remains attached to source i.

| Signal | global mismatch mean rho / AUROC | within-task mismatch mean rho / AUROC |
| --- | --- | --- |
| R_l2 | 0.055044 / 0.503775 | -0.048732 / 0.438333 |
| R_cos | 0.095353 / 0.523676 | -0.000533 / 0.467147 |
| R_rel | 0.048308 / 0.499039 | -0.026847 / 0.458937 |

The 5%–95% interval for mismatched R_l2 rho is [-0.015979,0.132292] globally and [-0.109277,0.012153] within tasks.
The moderate positive association seen with correct pairing substantially weakens; this is not a claim that every mismatched value is exactly zero.

Primary-metric results for each of the four individual seeds (rho/AUROC/AP):

| seed | rho | AUROC | AP |
| --- | ---: | ---: | ---: |
| 0 | 0.466205 | 0.748821 | 0.907736 |
| 1 | 0.474112 | 0.748776 | 0.907120 |
| 2 | 0.459168 | 0.745601 | 0.904137 |
| 3 | 0.474139 | 0.744468 | 0.907725 |

R_l2 pairwise rho across seeds is 0.989452–0.992782; seed0 vs M4 rho is 0.995886.
Individual-seed vs M4 rho ranges for R_cos and R_rel are 0.995710–0.996751 and 0.995546–0.996688, respectively.
All individual-seed classification results, pairwise comparisons, and within-transition standard deviations for all three metrics are preserved in summary.json; no best seed was selected post hoc.
Preservation of rankings with a single seed is not a measured speedup or a deployment guarantee.

## Artifacts and Recheck Evidence

- [Four-seed per-transition table: 1,488 rows](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/residuals/transitions_by_seed.csv)
- [Mean of four scalar distances: 372 rows](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/analysis/transitions_mean4.csv)
- [Complete statistics/tasks/seeds/MI/64 mismatches](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/analysis/summary.json)
- [R vs action-tail error scatter plot](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/analysis/future_residual_vs_tail.png)
- [Current drift vs action-tail error scatter plot](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/analysis/current_drift_vs_tail.png)
- [Faceted plot of 12 tasks](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1/analysis/per_task_future_residual.png)
- [Recheck record and task-instruction list for 36 episodes](RESULT_RECHECK.json) / [Read-only CPU recheck script](recheck_results.py)

The CSV includes suite/task/episode/transition_idx/probe_seed/R_l2/R_cos/R_rel/action_tail_rmse_K4/
action_tail_rmse_full_overlap/reliable_lt_0p1. The content, axes, thresholds, and task panels of all three plots were inspected.
The global plots do not have a separate color legend; use the faceted plot to identify individual tasks.

Verification went beyond completion markers: the 204-file frozen source, v2/pilot, nine artifact hashes, 36 episodes, 408 raw plans, and 372 latents were checked individually.
Checks covered lossless frame endpoints, E16 executed prefixes, initial noise/schedules, measured M4 calls, and source-prediction binding.
All three distances, float64 action labels, and drift were independently recomputed from tensors; the maximum label difference was 5.5062e-8, with identical threshold classifications.
AUC was independently recomputed using pairwise comparisons, AP using complete tie groups, and rho using rankdata+corrcoef; all MI/task/seed/64 actual-mismatch results matched on recomputation.
GPU models were not rerun, and worker artifacts were not overwritten. The worker marker retains
`scientific_conclusion_reviewed=false / experiment_B_complete=false`, since the automated script cannot make a scientific judgment.
This report and the independent recheck record supplement that marker with review without altering the originals.

## Deliverable Completion Checklist

| Request | Current evidence |
| --- | --- |
| Can the earlier 545 samples be replayed offline? | Original input audit: endpoints are recoverable, but native E10 GT is not; separate E16 authorization was obtained |
| Exact flow, one-shot reconstruction, and KV reuse | Frozen scheduler/probe/infer_action, v2 same-mode GPU verification, and 408 plan traces |
| Native temporal alignment and actual execution | 372 env_step/RGB endpoint pairs, lossless 5-frame training clips, and causal VAE slot1 |
| M4, K4/full, and fixed-threshold tables | 1488-row seed table and 372-row mean table, fully recomputed |
| Complete statistics for all three metrics, including task/MI/seed/drift/mismatch | Complete summary and this report; recomputation matched |
| Three scatter plots | All present, hashes verified, and visually inspected |
| Joint assessment beyond pooled positive correlation | Task/drift/noise/mismatch reviewed; heterogeneity, dependence, and lack of held-out evaluation explicitly noted |
| Observational only, without premature adaptation or speedup claims | Original Full actions were executed; no classifier, adaptive sigma/N, or predicted RGB decoding |
| Fixed scope and resources | 36 fixed episodes including 3 failures, one H100 SPOT worker, zero retries, SUCCEEDED |

Completion refers to **the authorized E16 version of Experiment B and its deliverables**, not to the feasibility of constructing strict GT for the earlier E10 data or completion of an adaptive closed-loop project.
A subsequent study of R→trust(p)→sigma requires a separately defined independent evaluation and safe-fallback protocol, plus additional authorization.
Source SHA: `b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`.
See [submission.json](submission.json) for the full command/image/AFS details and [AUTHORIZATION.md](AUTHORIZATION.md) for scope.
