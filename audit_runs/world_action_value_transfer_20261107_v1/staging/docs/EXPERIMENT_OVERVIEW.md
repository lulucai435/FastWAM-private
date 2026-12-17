# Fast-WAM Experiment Overview

Updated: 2026-09-23. Scope: the completed experiments and supporting audits in this workspace, through the Video-KV reuse audit `pt-7hlknbmx`.

This document summarizes each experiment's setting, purpose, and conclusion. Consolidated result tables are at the end. It groups implementation retries under their scientific experiment instead of treating each GPU job as a separate experiment. Historical reports and raw artifacts remain unchanged.

## 1. Common setting and terminology

The experiments use the released Fast-WAM checkpoint, two camera observations, language instruction, and proprioception. Unless a section states otherwise: action horizon **H=32**, action dimension **D=7**, **E=10** executed actions before replanning, full sampler **N=10**, sigma shift **5**, CPU-generated action noise with seed **42**, BF16 model inference, compiled Action-DiT, binary gripper handling, no action ensemble, and 30 initial simulator wait steps. Policy weights were not trained; the lightweight ridge probes below are separate diagnostic fits.

- **N / Action NFE:** number of Action-DiT evaluations in one sampling run. It is not the number of actions executed in the environment.
- **E:** actions executed from a generated chunk before the next planning call. E16 still generates H32 chunks; it executes their first 16 actions.
- **Proper N-step sampling:** construct a separate N-step schedule over the specified full interval, then run that sampler. Cold sampling spans sigma 1 to 0; partial-flow sampling spans its declared start sigma to 0. Neither is a prefix of the N10 trajectory. The shift-5 baseline is not a uniform actual-sigma grid with delta-sigma=0.1.
- **Previous-action prior:** align the preceding chunk's unexecuted tail to the current horizon. At E10, `p = [A_previous[10:32], zeros(10,7)]`. Initialization is `x_sigma = (1-sigma)*p + sigma*epsilon`. Zero-prior initialization is simply `sigma*epsilon`.
- **N-star:** the smallest proper N whose normalized full-H32 action RMSE from the same-state N10 reference is strictly below delta. It measures reference agreement, not task success or ground-truth action quality.
- **K4 / K10 / H32 error:** normalized-action RMSE over the first 4, first 10, or all 32 actions. Early action-tail audits instead align the old unexecuted tail with the new chunk and explicitly report the overlap length.
- **SR:** successful complete episodes divided by evaluated complete episodes. A planning state or transition is not an independent episode.
- **FAR:** among estimator-accepted, reference-resolved numerical steps, the fraction whose true local error exceeds the prescribed tolerance. It is not an episode failure rate.

The independent N=1,...,10 oracle sweep costs **55 Action-DiT evaluations per control state**. Reported oracle selected-N savings exclude this diagnostic cost and represent a hypothetical perfect selector, not measured acceleration. All cold proper-N candidates begin with the same noise and sigma=1 under the same current conditioning; their first forward does not receive the later schedule length as an input. See the [implementation/completion audit](ORACLE_DYNAMIC_N_AUDIT.md).

## 2. Evaluation sets and comparability

The principal matched closed-loop set is **4 suites x 3 selected tasks x 3 fixed initial states = 36 episodes per method**. Each suite contributes nine episodes. These are selected tasks 0/1/2, not the full LIBERO benchmark. Initial-state indices are not three different action-noise seeds: action noise remains seed 42.

| Suite | Selected task 0 | Selected task 1 | Selected task 2 |
| --- | --- | --- | --- |
| LIBERO-Spatial | Bowl between plate and ramekin -> plate | Bowl next to ramekin -> plate | Bowl from table center -> plate |
| LIBERO-Object | Alphabet soup -> basket | Cream cheese -> basket | Salad dressing -> basket |
| LIBERO-Goal | Open middle drawer | Bowl -> stove | Wine bottle -> cabinet top |
| LIBERO-10 / Long | Alphabet soup and tomato sauce -> basket | Cream cheese and butter -> basket | Turn on stove and place moka pot on it |

The data populations are deliberately kept separate:

- **Initial feasibility pilot:** four tasks, 12 successful episodes, 188 plans, 176 transitions; 95 sampled oracle states and 83 prior-bearing states.
- **Expanded feasibility audit:** 12 tasks, 37 attempts including one retained failure and 36 successes, 582 plans, 545 transitions; 295 oracle states and 258 prior-bearing states. This success-targeted collection is not the later fixed-36 SR denominator.
- **Matched E10 baseline:** fixed initial states 0/1/2, 35/36 successes, 558 plans, 522 transitions. The extra successful initial-state-3 trajectory from the early collection is excluded. This baseline is reused in several later comparisons, not counted as a new run every time it appears.
- **Oracle-visited states:** 550 at delta=.01 and 586 at delta=.02. These are different closed-loop trajectories, not the 295-state early audit or the 522 E10 baseline transitions.
- **Numerical integration set:** 72 frozen control states, the first and middle-index plan from each of 36 episodes. This is six sampled planning states per task, not six rollouts per task.
- **E12 / E16:** 36 matched episodes each; respectively 472/408 plans and 436/372 consecutive transitions. Their one-episode pilots are not pooled into the full results.
- **Video-KV audit:** the 522 transitions of the matched E10 baseline, including all 69 transitions from its failed episode. No new rollout is run.

Equal aggregate SR on 36 episodes is descriptive, not statistical equivalence. Methods can fail different episodes and encounter different observations after their actions diverge. Planning latency, Action NFE, and complete rollout wall-clock are different quantities and must not be substituted for one another.

## 3. Experiment-by-experiment explanation

### 01. Initial feasibility: action-tail reuse, warm starts, and oracle N-star

**Setting:** Four selected tasks and 12 baseline episodes. Experiment A compares aligned old/new chunks over 176 transitions. Experiment B tests previous-tail initialization at sigma=0/.25/.5/.75/1 with requested N=2/4/6/10 on 83 states. Experiment C tests proper cold N=1,...,10 on 95 states. Only normal N10 actions control the simulator.

**Purpose:** Establish whether nearby plans are redundant, whether partial-flow refinement can approach N10 with fewer evaluations, and whether required N varies by state.

**Outcome:** Short old-tail prefixes are often similar to new actions; sigma=.75/N2 improves overlap error against cold N2; N-star varies. These are feasibility signals, not reduced-N closed-loop success. The favorable warm-start setting was selected from an exploratory grid. [Report](/share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit/analysis/REPORT.md).

### 02. Expanded feasibility and matched-prior ablation

**Setting:** Expand to 12 tasks and 37 recorded episodes. Compare true previous tail, same-task shuffled tail, and zero prior at the same sigma=.75 and N=2/4, with identical current inputs and noise. Use 545 tail comparisons, 295 oracle states, and 258 matched prior-bearing states.

**Purpose:** Separate the benefit of the actual old action content from the benefit of shortening the flow interval.

**Outcome:** Warm starts improve over cold low-N sampling, but zero prior already explains much of the gain. True prior is only slightly better than zero at N2 and worse in mean error at N4; there is no consistent cross-task prior-content advantage. [Report](../audit_runs/followup_20260912_v1/analysis/REPORT.md).

### 03. Video-DiT temporal feature drift versus N-star

**Setting:** Reuse the 295 labeled states; compute consecutive drift on 258 states with predecessors. Extract token-mean hidden/K/V vectors at layers 0/7/14/22/29 and compare cosine/relative-L2 drift against proprioception and pixel baselines. No new oracle or rollout.

**Purpose:** Test whether changes in the visual representation indicate how many action sampling steps are needed.

**Outcome:** The best of 30 predeclared Video drift signals has only weak correlation with N-star and does not survive the reported multiple-comparison correction. This is not a validated allocation signal. [Completion and source links](FEATURE_NSTAR_COMPLETION.md).

### 04. Current Video features versus first Action-DiT features

**Setting:** On the same 295 states, fit lightweight ridge probes from current absolute Video features, first-sigma-1 Action features, proprioception, or concatenations. Twelve leave-one-task-out folds; standardization and inner tuning use training tasks only.

**Purpose:** Determine which already-available representation best predicts N-star on unseen tasks.

**Outcome:** First Action features outperform Video features and fixed-median/proprio controls, but under-prediction remains substantial. These are diagnostic regressors, not deployed adaptive samplers. [Report](../audit_runs/current_action_nstar_20260913_v1/analysis/REPORT.md).

### 05. Training-free first-forward scalar scores

**Setting:** Evaluate 24 predeclared scalar reductions of first-forward hidden tokens, velocity, reconstructed clean action, and depth changes on the existing 295-state set. Extraction adds no Action forward beyond the normal replay.

**Purpose:** Find a simple difficulty score without training a predictor.

**Outcome:** Layer-29 token dispersion (`d29`) and clean-action first differences show strong descriptive ranking association with N-star. Correlation motivates a calibration test; it does not specify a safe absolute N rule. [Report](../audit_runs/first_step_scalar_20260914_v5/analysis/REPORT.md).

### 06. Oracle Dynamic-N closed-loop evaluation: delta=.01 and .02

**Setting:** At every planning event, independently run all proper N=1,...,10 candidates using identical current inputs/noise, choose the smallest full-H32 RMSE below delta, and actually execute that candidate's prefix. Run 36 matched episodes per delta against the reused Fixed-N10 baseline.

**Purpose:** Test whether state-dependent lower-N actions can work in closed loop when selection has access to the N10 answer.

**Outcome:** Delta=.01 matches the baseline's aggregate 35/36 SR with mean selected N=4.873; delta=.02 gives 34/36 with mean N=3.041. The sweep itself still costs 55 NFE per state. Alternative-delta labels recomputed on one rollout are offline sensitivity results, not additional closed-loop experiments. [Delta=.01](ORACLE_DYNAMIC_N_AUDIT.md), [delta=.02](/share/L202500128/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_delta002_v8/analysis/REPORT.md).

### 07. Training-free d29-to-N calibration across tasks

**Setting:** Extract d29 on 550 delta=.01 oracle-visited states. Build fixed monotone lookup rules from either four or eight calibration tasks, then evaluate held-out tasks. Primary nominal coverage parameter is 90%; 80%/95% are sensitivity analyses.

**Purpose:** Convert a correlated scalar into a transferable absolute compute-allocation rule.

**Outcome:** Held-out under-allocation varies substantially by calibration subset; eight tasks do not consistently fix it. The prefix-based construction also does not guarantee 90% coverage for the combined assigned-N rule, even on calibration data. No rule was deployed. [Report](../audit_runs/token_dispersion_calibration_20260915_v1/FINAL_REPORT.md).

### 08. d29 mapping consistency across rollout instances

**Setting:** CPU-only three-fold analysis of the same 550 states. Each fold calibrates on two episodes per task and tests the remaining episode. Compare frozen functions on a common observed score population.

**Purpose:** Check whether changing initial-state instances within the same tasks changes the allocation rule.

**Outcome:** The three rules usually assign the same or adjacent N. This is within-task instance consistency, not unseen-task transfer or closed-loop validation. [Report](../audit_runs/d29_instance_kfold_20260915_v1/analysis/REPORT.md).

### 09. d29 mapping consistency across task subsets

**Setting:** Apply the six existing four-/eight-task calibration maps to exactly the same 550 observed d29 values, without refitting or using N-star labels in the primary comparison.

**Purpose:** Distinguish population changes from instability of the absolute d29-to-N mapping itself.

**Outcome:** Four-task maps often differ by multiple N steps on identical scores. Eight-task maps are more consistent but still subset-dependent. This weakens the small-calibration-set/global-allocator claim despite positive rank correlation. [Report](../audit_runs/d29_cross_task_mapping_consistency_20260915_v1/analysis/REPORT.md).

### 10. Phase 1: local integration-error estimator audit

**Setting:** On 72 frozen states, use nine interior proper-N10 anchor points and candidate step ratios .5/1/2/4/8 plus direct-to-zero. Compare an estimator built from cached consecutive velocities against independent 50/100/200-substep references. Fixed atol=.001, rtol=.01; BF16 model forwards with FP32 numerical accumulation.

**Purpose:** Test whether numerical error can guide future step size without extra Action-DiT evaluations. The dense 200 steps are offline numerical references, not the executed baseline policy.

**Outcome:** All 3,888 candidates have resolved references, but pooled low FAR hides a late-flow failure region; unrestricted use receives a No-Go. The terminal job failed in a post-processing verifier on a float-rounding tolerance, not in data collection. The saved README documents this; no final `VERIFICATION.json` is present in the inspected Phase-1 directory, so this overview does not relabel it as fully verified. [Report](/share/L202500128/ckpt/FastWAM/audits/20260916_local_integration_error_v6/local_error_audit/README.md).

### 11. Phase 2: offline adaptive integration replay

**Setting:** Run complete adaptive paths on the same 72 states with fixed atol=.001, rtol=.01, rho_max=4. Bootstrap with the first proper-N10 interval; select later steps using cached velocities. Dense references are computed only after decisions are frozen. No environment execution.

**Purpose:** Test the estimator on states produced by its own adaptive integration, rather than only on baseline anchor states.

**Outcome:** Mean NFE falls to 5.292, but adaptive-path FAR rises to 52.10%. Better aggregate endpoint error than Fixed-10 does not make the local estimator calibrated. The numerical reliability verdict is No-Go. [Report](/share/L202500128/ckpt/FastWAM/audits/20260916_adaptive_replay_v1/adaptive_replay/README.md).

### 12. Phase 3: adaptive integration in closed loop

**Setting:** A separately authorized 36-episode E10 evaluation of the unchanged Phase-2 controller. No oracle, dense reference, d29, trained allocator, or task-specific tuning enters execution.

**Purpose:** Measure actual task success and compute despite the earlier numerical-calibration failure; this is a different empirical question, not a reversal of that failure.

**Outcome:** 34/36 SR at mean NFE=5.949. It passed the predeclared comparison gates against Fixed-10, but the later compute-matched fixed-N comparison changes the practical conclusion. [Report](/share/L202500128/ckpt/FastWAM/audits/20260916_adaptive_closed_loop_v1/closed_loop_adaptive/README.md).

### 13. Fixed-N5/N6/N7 closed-loop controls

**Setting:** Three independent proper full-span fixed samplers, each evaluated on the same 36 episodes at E10, using N from the first plan onward. Compare with historical Fixed-10 and Adaptive.

**Purpose:** Determine whether adaptive allocation is better than simply using a smaller fixed N at comparable compute.

**Outcome:** Fixed-6 has higher SR and lower mean total Action NFE per episode than Adaptive, satisfying the predeclared dominance criterion. The current adaptive controller has not demonstrated an advantage over this simple baseline. [Report](/data/ckpt/FastWAM/audits/20260918_fixed_n_closed_loop_v5/fixed_n_baselines/README.md).

### 14. Future-prediction feasibility and probe implementation audit

**Setting:** Check existing E10 records and validate a one-shot native future-slot Video-DiT probe on one frozen state in eager and compiled modes, with four fixed probe seeds. The probe reuses observation KV; it makes no additional Action-DiT calls.

**Purpose:** Establish correct time alignment, cache lifetime, RNG preservation, and action invariance before interpreting future-prediction residuals.

**Outcome:** Native future slot 1 ends at +16 actions under the training cadence, so the old E10 endpoints cannot substitute for its full ground truth. The revised same-mode implementation audit passes; old eager/compiled differences are not misidentified as probe regressions. This is an implementation result, not an SR or reliability result. [Probe report](../audit_runs/future_prior_probe_20260919_v2/RESULTS.md), [alignment notes](FUTURE_PRIOR_FEASIBILITY.md).

### 15. E16 future-residual reliability: pilot and full study

**Setting:** First a one-episode pilot, then a separate 36-episode Full-N10/E16 run. Save real frames at offsets 0/4/8/12/16; compare native one-shot future latent predictions with causal-VAE ground truth. Four seeds are averaged as scalar residuals. Compare residual with old-tail/new-action K4 error and fixed reliability label error<.1.

**Purpose:** Test whether prediction mismatch identifies when the old action tail is stale.

**Outcome:** The pilot establishes the pipeline but is inconclusive. The full study has 33/36 SR and 372 transitions, and supports a state-dependent reliability association beyond the tested controls. Residuals never control actions, so neither adaptive safety nor acceleration is demonstrated. [Pilot](../audit_runs/future_prior_e16_pilot_20260919_v1/RESULTS.md), [full report](../audit_runs/future_prior_e16_full_20260919_v1/RESULTS.md).

### 16. E12 causal partial-future reliability: pilot and full study

**Setting:** Full N10 with E12; one-episode pilot followed by 36 matched episodes. Decode predicted +4/+8/+12 frames and compare with observations available by t+12 in RGB and frozen single-frame VAE feature space. Do not use realized +16 or a complete future-GT latent. Primary signal is mean RGB residual across +4/+8/+12, averaged over four seeds.

**Purpose:** Obtain an earlier causal reliability signal while retaining a shorter action execution interval than E16.

**Outcome:** Full E12 yields 35/36 SR and 436 transitions. The primary residual has modest predictive association; effects vary by task and representation. It remains an observational audit without a deployed reuse gate. [Pilot](../audit_runs/future_prior_e12_pilot_20260921_v1/RESULTS.md), [full report](../audit_runs/future_prior_e12_full_20260921_v1/RESULTS.md).

### 17. E10/E12/E16 timing and reliability-probe cost

**Setting:** Recover matched historical call counts; benchmark one frozen state per suite on H100. Separately measure ordinary planning, synchronized components, a single-seed E12 RGB/feature probe, and short simulator action fragments. No new scientific SR trial.

**Purpose:** Check whether fewer replans or cached actions can save/hide planning latency, and whether the reliability probe costs less than the computation it might avoid.

**Outcome:** A normal plan averages 83.87 ms. Two/six cached simulator actions provide timing headroom, but this is not demonstrated asynchronous control. RGB/feature probes cost 0.879/1.281 full plans, making gating expensive. Historical planning-time savings are benchmark estimates, not recovered end-to-end rollout speedups. [Report](../audit_runs/timing_e10_e12_e16_20260922/RESULTS.md).

### 18. Closed-loop N2 refinement and previous-tail attribution

**Setting:** Three new policies, each with one Full-N10 bootstrap per episode: Cold N2 (sigma=1), Zero-prior N2 (sigma=.75), and Previous-prior N2 (sigma=.75). Thereafter each follows its own generated actions and previous tail. 108 new episodes plus 558 offline N10 baseline input replays for timing.

**Purpose:** Test whether partial-flow N2 preserves task success and whether the previous tail helps beyond zero initialization at the same sigma.

**Outcome:** Zero prior gives 35/36, cold gives 34/36, previous prior gives 33/36. Previous prior has no zero-fails/previous-succeeds example at N2; two discordant episodes favor zero. The measured planning-time reduction for zero N2 is 29.07%. [Report](../audit_runs/previous_action_refinement_20260922_v1/RESULTS.md).

### 19. Closed-loop N1 refinement: sigma and prior ablations

**Setting:** Four new methods: zero/previous prior crossed with sigma=.75/.50, exactly one Action forward after a Full-N10 bootstrap. Each runs 36 matched episodes; 144 new episodes total. No post-bootstrap teacher, future probe, or adaptive rule.

**Purpose:** Test whether one refinement step is enough and whether increasing the prior coefficient improves previous-tail usefulness.

**Outcome:** Three methods reach 35/36; zero N1 at .75 gives 34/36. At .75 the previous prior rescues one episode; at .50 it rescues one and loses another. There is no consistent aggregate prior advantage. Zero N1 at .50 has the lowest observed total planning time in this comparison, but the small difference from previous N1 at .50 is not an established timing advantage. These are N10-bootstrap policies, not all-N1-from-reset policies. [Report](../audit_runs/n1_refinement_20260922_v1/RESULTS.md).

### 20. Offline Video-KV reuse

**Setting:** On all 522 E10 baseline transitions, compare current fresh KV with the immediately preceding observation's KV under Full N10 and Zero N1/sigma=.5. Current explicit proprioception/text, noise, schedule, and other Action inputs remain paired. Include same-KV replay, fixed wrong-task KV, VAE-latent drift, layerwise oracle KV drift, and synchronized timing. No rollout or gate training.

**Purpose:** Determine whether skipping the current Video-DiT prefill saves useful time without materially changing actions, and whether cheap latent drift identifies safe reuse states.

**Outcome:** Reuse saves 8.62%/13.83% mean planning latency for N10/N1, but mean K10 action RMSE is about .30. Latent drift tracks KV drift much better than it tracks action error. Same-KV replay is exactly zero; wrong-task KV approximately doubles mean error. This does not establish a safe reuse gate or any KV-reuse SR. Genuine old KV can implicitly encode old proprioception; only the explicit current Action conditioning is guaranteed fresh. [Full report](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/RESULTS.md), [completion](../audit_runs/video_kv_reuse_20260923_v3/COMPLETION.md).

## 4. Current interpretation

The strongest measured low-compute closed-loop candidates on this small matched set are simple policies: Fixed-6, Zero-prior N2/sigma=.75, and several N1 variants after an N10 bootstrap all reach the same aggregate 35/36 count as Full N10. This is not a general equivalence claim.

The earlier mechanisms need separate qualifications. N-star is state-dependent, but absolute score-to-N calibration does not transfer reliably across the tested task subsets. The adaptive integration controller saves NFE but is numerically uncalibrated and is dominated by Fixed-6 in the observed SR/episode-NFE comparison. Previous-action priors do not show a stable advantage over matched zero priors. Future-residual signals contain information but have meaningful probe cost. Direct Video-KV reuse saves prefill time but introduces large action discrepancies on many states.

Failed infrastructure attempts, stopped jobs, and pilot retries are not extra policy trials. In particular, KV v1 failed before inference because `/share` was missing; v2 was SPOT-reclaimed after 56 transitions; v3 completed all 522. Only v3 supplies the final KV table. Phase-1's separate verifier-status caveat is retained above. No new job, predictor, controller, or threshold was introduced to prepare this overview.

## 5. Consolidated experimental results

### 5.1 Closed-loop success on the matched 36-episode set

Each suite cell is successful episodes out of **9**, not a full-suite benchmark score. `Bootstrap` means one N10 call at the beginning of each episode, followed by the named policy. All rows use fresh observation KV; **none measures the success rate of stale-KV reuse**. Historical baselines are reused, not new independent replications. E12/E16 include observational probes that do not change executed actions.

Sources: [oracle .01](ORACLE_DYNAMIC_N_AUDIT.md), [oracle .02](/share/L202500128/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_delta002_v8/analysis/closed_loop_success.csv), [fixed N](/data/ckpt/FastWAM/audits/20260918_fixed_n_closed_loop_v5/fixed_n_baselines/episode_results.csv), [adaptive](/share/L202500128/ckpt/FastWAM/audits/20260916_adaptive_closed_loop_v1/closed_loop_adaptive/matched_episodes.csv), [N2](../audit_runs/previous_action_refinement_20260922_v1/RESULT_RECHECK.json), [N1](../audit_runs/n1_refinement_20260922_v1/RESULT_RECHECK.json), [E12](../audit_runs/future_prior_e12_full_20260921_v1/RESULTS.md), [E16](../audit_runs/future_prior_e16_full_20260919_v1/RESULT_RECHECK.json).

| Method | E | N10 bootstrap | Spatial | Object | Goal | Long | Total | SR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full N10, sigma=1 | 10 | N10 throughout | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 | 97.22% |
| Oracle proper-N, delta=.01 | 10 | No | 9/9 | 9/9 | 8/9 | 9/9 | 35/36 | 97.22% |
| Oracle proper-N, delta=.02 | 10 | No | 9/9 | 9/9 | 8/9 | 8/9 | 34/36 | 94.44% |
| Adaptive integration, Phase 3 | 10 | No | 9/9 | 8/9 | 9/9 | 8/9 | 34/36 | 94.44% |
| Fixed N5, sigma=1 | 10 | No | 9/9 | 9/9 | 9/9 | 7/9 | 34/36 | 94.44% |
| Fixed N6, sigma=1 | 10 | No | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 | 97.22% |
| Fixed N7, sigma=1 | 10 | No | 9/9 | 9/9 | 8/9 | 7/9 | 33/36 | 91.67% |
| Cold N2, sigma=1 | 10 | Yes | 9/9 | 8/9 | 8/9 | 9/9 | 34/36 | 94.44% |
| Zero N2, sigma=.75 | 10 | Yes | 9/9 | 9/9 | 8/9 | 9/9 | 35/36 | 97.22% |
| Previous N2, sigma=.75 | 10 | Yes | 9/9 | 9/9 | 8/9 | 7/9 | 33/36 | 91.67% |
| Zero N1, sigma=.75 | 10 | Yes | 9/9 | 9/9 | 9/9 | 7/9 | 34/36 | 94.44% |
| Previous N1, sigma=.75 | 10 | Yes | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 | 97.22% |
| Zero N1, sigma=.50 | 10 | Yes | 9/9 | 9/9 | 8/9 | 9/9 | 35/36 | 97.22% |
| Previous N1, sigma=.50 | 10 | Yes | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 | 97.22% |
| Full N10, sigma=1 | 12 | N10 throughout | 9/9 | 9/9 | 9/9 | 8/9 | 35/36 | 97.22% |
| Full N10, sigma=1 | 16 | N10 throughout | 8/9 | 9/9 | 9/9 | 7/9 | 33/36 | 91.67% |

### 5.2 Action-DiT compute accounting

These are counts, not wall-clock speedups. N1/N2 totals include all 36 N10 bootstraps. Oracle selected totals are hypothetical execution costs: actual independent-sweep costs are **30,250** NFE for delta=.01 and **32,230** for delta=.02. E12/E16 normal Action NFE excludes their extra Video probes. Totals follow each method's own trajectory length.

Sources: the SR sources above; [fixed/adaptive compute](/data/ckpt/FastWAM/audits/20260918_fixed_n_closed_loop_v5/fixed_n_baselines/compute_summary.csv), [oracle .01 compute](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/episode_compute.csv), [oracle .02 summary](/share/L202500128/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_delta002_v8/analysis/summary.json), [E-horizon accounting](../audit_runs/timing_e10_e12_e16_20260922/RESULTS.md).

| Method | Planning calls / 36 episodes | Action NFE per plan, or selected mean | Total Action NFE | Mean NFE / episode |
| --- | ---: | ---: | ---: | ---: |
| Full N10 / E10 | 558 | 10 | 5,580 | 155.00 |
| Oracle delta=.01, selected only | 550 | 4.873 | 2,680 | 74.44 |
| Oracle delta=.02, selected only | 586 | 3.041 | 1,782 | 49.50 |
| Adaptive / E10 | 593 | 5.949 | 3,528 | 98.00 |
| Fixed N5 / E10 | 624 | 5 | 3,120 | 86.67 |
| Fixed N6 / E10 | 565 | 6 | 3,390 | 94.17 |
| Fixed N7 / E10 | 632 | 7 | 4,424 | 122.89 |
| Cold N2 / E10 | 569 | 2 after bootstrap | 1,426 | 39.61 |
| Zero N2, sigma=.75 / E10 | 569 | 2 after bootstrap | 1,426 | 39.61 |
| Previous N2, sigma=.75 / E10 | 639 | 2 after bootstrap | 1,566 | 43.50 |
| Zero N1, sigma=.75 / E10 | 615 | 1 after bootstrap | 939 | 26.08 |
| Previous N1, sigma=.75 / E10 | 567 | 1 after bootstrap | 891 | 24.75 |
| Zero N1, sigma=.50 / E10 | 561 | 1 after bootstrap | 885 | 24.58 |
| Previous N1, sigma=.50 / E10 | 561 | 1 after bootstrap | 885 | 24.58 |
| Full N10 / E12 | 472 | 10 | 4,720 | 131.11 |
| Full N10 / E16 | 408 | 10 | 4,080 | 113.33 |

### 5.3 Measured planning latency for N2/N1 policies

The Full-N10 denominator is **47.145650 s**, measured by replaying all 558 historical baseline inputs, not by rerunning baseline environments. Reduced-N totals are measured on their own new-policy trajectories and include bootstrap; steady means exclude bootstrap. Environment stepping, loading, compilation, validation, and I/O are excluded. N1 reuses the earlier N10/N2 measurements, so cross-job clock/load variation remains a limitation. No historical total rollout-time speedup is claimed.

Sources: [N2 report](../audit_runs/previous_action_refinement_20260922_v1/RESULTS.md), [N1 report](../audit_runs/n1_refinement_20260922_v1/RESULTS.md).

| Method | SR | Steady mean plan, ms | Total planning, s | Total planning speedup | Total planning reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full N10 input replay | 35/36 historical | 84.490 | 47.145650 | 1.000x | 0.00% |
| Cold N2, sigma=1 | 34/36 | 56.981 | 33.549336 | 1.405x | 28.84% |
| Zero N2, sigma=.75 | 35/36 | 56.869 | 33.438704 | 1.410x | 29.07% |
| Previous N2, sigma=.75 | 33/36 | 56.982 | 37.505882 | 1.257x | 20.45% |
| Zero N1, sigma=.75 | 34/36 | 53.772 | 34.417265 | 1.370x | 27.00% |
| Previous N1, sigma=.75 | 35/36 | 53.846 | 31.843387 | 1.481x | 32.46% |
| Zero N1, sigma=.50 | 35/36 | 53.337 | 31.122322 | 1.515x | 33.99% |
| Previous N1, sigma=.50 | 35/36 | 53.592 | 31.259085 | 1.508x | 33.70% |

### 5.4 Offline diagnostic and calibration results

The outcomes below are not SR measurements. Each experiment number links conceptually to the setting and source in Section 3. Correlations on different populations or labels are not a head-to-head leaderboard.

| Experiment | Evaluated population | Main numerical result | Interpretation |
| --- | --- | --- | --- |
| 01A: initial tail reuse | 176 transitions | K4 mean/median RMSE .0763/.0297; 85.2% below .1 | Frequent short-prefix similarity, not unconditional reuse |
| 01B: initial warm refinement | 83 states | Sigma=.75/N2 overlap error .02044 cold -> .01211 warm, 40.8% lower | Exploratory grid result; does not isolate prior content |
| 01C: initial proper-N oracle | 95 states | Delta=.01 N-star min/median/max = 2/4/9 | State-dependent reference agreement |
| 02A: expanded tail reuse | 545 transitions | K4 mean/median .0671/.0319; 89.5% below .1 | Broad short-prefix redundancy, with outliers |
| 02B: matched prior ablation | 258 states | True vs zero mean overlap error: 2.0% lower at N2, 19.0% higher at N4 | No stable true-prior advantage |
| 02C: expanded oracle labels | 295 states | Delta=.01 N-star median 4, range 2-10 | N-star varies within all 12 tasks |
| 03: Video temporal drift | 258 predecessor states | Best rho=.171; task-adjusted .114; BH q=.146 | Weak exploratory association |
| 04: current-feature ridge | 295 held-out-task predictions per variant | Action rho=.676 / N-MAE 1.275; Video .507 / 1.485; median baseline MAE 1.637 | Action features stronger; 30.8% under-prediction remains |
| 05: first-forward scalar | 295 states | d29 rho=.618, task-macro .553, same-sign 11/12 tasks | Strong descriptive ranking, not an absolute allocator |
| 07: cross-task calibration | 550 states, six task splits | Four-task under-allocation 25.00%/22.83%/8.01%; eight-task 12.39%/8.28%/32.52% | Nominal coverage does not transfer reliably |
| 08: instance consistency | 550 common scores | Three maps agree exactly on 53.82%; spread <=1 on 99.27%; OOF mean N=6.296 | Stable within-task instances, not unseen-task proof |
| 09: task-subset consistency | Same 550 scores under frozen maps | Four-task spread >=2 on 59.09%, >=3 on 31.64%; eight-task spread >=2 on 33.09% | Absolute allocation depends on calibration tasks |
| 10: local-error Phase 1 | 72 states, 3,888 candidates | Rho=1 pooled FAR 1.87%, late-flow FAR 17.91%; rho=2 P99 underestimation 6.18x | No universal calibration; verifier-status caveat applies |
| 11: adaptive replay Phase 2 | 72 states, 309 post-bootstrap steps | FAR 161/309=52.10%; mean NFE 5.292; median endpoint WRMS 7.093 vs Fixed-10 10.196 | Compute saving does not validate local-error control |
| 14: future-probe validation | One frozen state, eager + compiled | Same-mode action RMSE 0; cache/RNG invariance passes; four probes add zero Action calls | Implementation gate passed, no reliability/SR evidence |
| 15: E16 pilot | 25 transitions, one episode | Primary residual rho=.257, AUROC=.619 | Pipeline passes; insufficient scientific sample |
| 15: E16 full residual | 372 transitions | R_l2 pooled/task-demeaned rho=.471/.400; AUROC=.748, AP=.907 | Reliability association, not an intervention |
| 16: E12 pilot | 25 transitions, one episode | Primary RGB R4_12 rho=-.072, AUROC=.561 | Inconclusive pilot; not pooled into full result |
| 16: E12 full residual | 436 transitions | Primary RGB R4_12 rho=.202/.187; AUROC=.707, AP=.932 | Modest causal-in-time signal; reliable-label prevalence 87.39% |

### 5.5 E-horizon timing and probe overhead

Source: [timing report](../audit_runs/timing_e10_e12_e16_20260922/RESULTS.md). Estimated historical planning totals use suite-wise call counts times frozen-state benchmark means; they are not measured historical totals. The normal 83.87 ms benchmark uses uninstrumented complete calls; separately synchronized component sums must not be substituted for it.

| Quantity | Result | Measurement status |
| --- | ---: | --- |
| Ordinary Full-N10 plan | 83.87 ms mean | Measured, 40 steady frozen-state calls across four suites |
| Observation Video prefill | 7.16 ms mean | Separately instrumented component |
| Text encoding | 19.21 ms mean | Recomputed per plan, separately instrumented |
| E10 / E12 / E16 normal Action NFE | 5,580 / 4,720 / 4,080 | Historical counts on matched episodes |
| E10 / E12 / E16 planning totals | 46.52 / 39.35 / 33.97 s | Benchmark estimates, not historical timers |
| E12 / E16 estimated planning reduction vs E10 | 15.41% / 26.98% | Estimates; no end-to-end speedup claim |
| Two / six simulator actions | 250.61 / 757.80 ms mean | Measured OSMesa fragments; not robot-rate timing |
| Single-seed RGB reliability probe | 73.72 ms = .879 plans | Measured eager helper path |
| Single-seed VAE-feature reliability probe | 107.44 ms = 1.281 plans | Includes six single-frame VAE encodes |

### 5.6 Video-KV reuse: final paired offline results

Source: [verified full report](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/RESULTS.md), [summary JSON](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/SUMMARY.json). All **522 transitions** passed verification; saved report and summary matched a read-only CPU recomputation. These are normalized action discrepancies on recorded N10 trajectories, not reuse-policy success rates. No reuse threshold was selected. Timing includes repeated text encoding, current VAE encoding, and synchronization overhead.

| Metric | Full N10 | Zero N1, sigma=.5 |
| --- | ---: | ---: |
| Mean / median K4 RMSE | .286823 / .238508 | .283038 / .242006 |
| Mean / median K10 RMSE, primary | .306917 / .268764 | .302989 / .266204 |
| Mean / median H32 RMSE | .350517 / .377021 | .346202 / .372504 |
| Fraction K10 error < .01 | 7.09% | 7.09% |
| Fraction K10 error < .02 | 8.24% | 8.24% |
| Fraction K10 error < .05 | 11.30% | 11.30% |
| Latent L2 -> K10 rho, pooled / task-demeaned | .160 / .227 | .163 / .231 |
| Latent relative L2 -> K10 rho, pooled / task-demeaned | .181 / .225 | .185 / .230 |
| Latent cosine -> K10 rho, pooled / task-demeaned | .174 / .204 | .179 / .209 |
| Aggregate relative KV drift -> K10 rho, pooled / task-demeaned | .269 / .307 | .273 / .313 |
| Latent L2 -> aggregate relative KV drift rho, pooled / task-demeaned | .748 / .890 | .748 / .890 |
| Same-KV H32 RMSE, maximum | 0 | 0 |
| Wrong-task KV mean K10 RMSE | .604639 | .596708 |
| Wrong-task KV / previous-KV mean error ratio | 1.970x | 1.969x |
| Fresh Video prefill, mean ms | 7.543 | 7.505 |
| Cheap latent drift, mean ms | .326 | .330 |
| Fresh complete planning, mean ms | 84.613 | 51.142 |
| Reused-KV complete planning, mean ms | 77.316 | 44.071 |
| Reduction of mean planning latency | 8.62% | 13.83% |
| KV-reuse closed-loop SR | Not evaluated | Not evaluated |
