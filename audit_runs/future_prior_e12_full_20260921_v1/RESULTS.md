# Experiment C0 — E12 Causal Partial-Future Reliability Audit

Review status: all worker stages succeeded, the full independent numerical recheck passed, and all 12 figures were visually inspected. This is the reviewed C0 result, not a policy-intervention result.

## Result and interpretation

The fixed 36-episode E12 run achieved **35/36 successes (97.22%)**, with 472 planning calls and 436 consecutive replanning transitions. There are 381 reliable transitions and 55 stale transitions at the fixed normalized-action threshold e_K4 < 0.1 (reliable fraction 87.39%).

The data support a **modest, prediction-specific causal reliability signal available at t+12**, not a universally reliable gate for action reuse. For the predeclared RGB accumulated signal R4_12, pooled rho=0.201942, task-demeaned rho=0.186918, AUROC=0.707468 and AP=0.932411. Correct pairing outperforms both global and within-task mismatches. Both representations retain positive task-demeaned association, and seed rankings are stable.

Important limits: effects are heterogeneous across tasks; some task correlations are zero or negative; 436 transitions are nested within just 36 episodes; no held-out operating threshold or intervention was tested. High AP must be interpreted relative to 87.39% reliable prevalence. Action similarity to a fresh full-policy plan is a proxy, not proof that reusing the old tail succeeds safely.

The proper next research stage, subject to separate implementation/resource authorization, is a bounded **reuse / light refinement / full regeneration method experiment**, not another residual-only sweep or a dynamic-N predictor. This audit alone does not justify deploying that controller or claiming speedup.

## 1. Run identity and fixed evaluation set

Job: `pt-46sjutwc`, original pool `computing-cluster-01e-02`, one SPOT GPU, zero retries. Created 2026-09-21 15:59:05 +08:00; ran 16:28:47–17:16:53 +08:00 (48m06s). Actual hardware was NVIDIA H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8. The four-hour execution limit was not reached.

Source: 213-file frozen pilot `source_v2`, content SHA256 `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`; base commit `7faa71108368fbb3b6885649f112af607427a2d4`. The source/asset gates passed, and no metric or policy was changed in response to the pilot. Frozen CPU preparation tests: 78 passed, one optional historical fixture skipped. [Runtime and exact commands](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/runtime.json), [submission](submission.json), [authorization](AUTHORIZATION.md).

Exactly four suites × tasks 0/1/2 × fixed initial states 0/1/2 were evaluated. Initial-state vectors and instructions match the reviewed E16 matched set. Failures were retained, never replaced. The separate one-episode pilot is not pooled into these results.

| Suite | Successes / episodes | SR |
| --- | --- | --- |
| libero_10 | 8/9 | 88.89% |
| libero_goal | 9/9 | 100.00% |
| libero_object | 9/9 | 100.00% |
| libero_spatial | 9/9 | 100.00% |

The only failed episode is `libero_10/task2/ep1`, “turn on the stove and put the moka pot on it,” ending at the 700-action limit. It contributes 58 transitions and remains in every primary result. The 36 episodes total 5,487 control actions, excluding 30 initial wait actions per episode.

The E12 count equals the historical matched E10 count (35/36) recorded in the [original request](../../docs/FUTURE_PRIOR_E12_C0_REQUEST.md), while E16 was 33/36. These historical values are context, not new E10/E16 runs in C0, an E-sweep, statistical equivalence result, or evidence that the same episode failed at each E.

| Task | Instruction | Successes | Transitions |
| --- | --- | --- | --- |
| libero_10/task0 | put both the alphabet soup and the tomato sauce in the basket | 3/3 | 64 |
| libero_10/task1 | put both the cream cheese box and the butter in the basket | 3/3 | 60 |
| libero_10/task2 | turn on the stove and put the moka pot on it | 2/3 | 92 |
| libero_goal/task0 | open the middle drawer of the cabinet | 3/3 | 29 |
| libero_goal/task1 | put the bowl on the stove | 3/3 | 19 |
| libero_goal/task2 | put the wine bottle on top of the cabinet | 3/3 | 19 |
| libero_object/task0 | pick up the alphabet soup and place it in the basket | 3/3 | 35 |
| libero_object/task1 | pick up the cream cheese and place it in the basket | 3/3 | 28 |
| libero_object/task2 | pick up the salad dressing and place it in the basket | 3/3 | 26 |
| libero_spatial/task0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 3/3 | 16 |
| libero_spatial/task1 | pick up the black bowl next to the ramekin and place it on the plate | 3/3 | 27 |
| libero_spatial/task2 | pick up the black bowl from table center and place it on the plate | 3/3 | 21 |

## 2. Exact observational protocol

Released Full FastWAM uses H=32, proper N=10, sigma shift=5, seed=42, bf16, compiled Action-DiT, CPU action RNG, text CFG=1, binarized gripper, no action ensemble, no tiled VAE and 30 wait steps. Normal action generation remains unchanged. Execution interval alone changes to E=12.

At planning t, the normal observation prefill produces observation latent z0 and cached video K/V. Each probe uses that same K/V and conditioning with fixed seed 0,1,2 or 3 at native future slot1, sigma=1, timestep=1000. The one-shot prediction is zhat1=epsilon-vhat1. There are no extra Action-DiT calls, observation prefills, or text embeddings, and probe RNG checks leave action RNG unchanged. Probe residuals never modify environment actions.

Execute the first 12 actions; save lossless dual-camera RGB at offsets [0,4,8,12]; replan normally at exactly t+12. Every analyzed transition has a 12-action environment-step difference, and the previous realized endpoint equals the next planning observation. Terminal plans without another replan are censored from transition statistics: 472 plans minus 36 terminal plans = 436 transitions. This does not discard failed episodes.

In normalized action space:

- Primary e_K4 = RMSE(old[12:16], new[0:4]).
- Secondary e_full20 = RMSE(old[12:32], new[0:20]).
- Fixed label Y=1[e_K4 < 0.1]; reliability score=-R.

Mean e_K4=0.085876, median=0.034382; mean e_full20=0.109460. Every per-transition label and M4 residual is in [transitions_mean4.csv](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/transitions_mean4.csv); every per-seed residual is in [transitions_by_seed.csv](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/residuals/transitions_by_seed.csv).

## 3. Released-weight decoder indexing and representations

The runtime indexing test used the actual `VideoVAE38_` decoder and released VAE weights:

| Input chunk | first_chunk | Output count | Temporal offsets |
| --- | --- | --- | --- |
| z0 | true | 1 | 0 |
| zhat1 | false | 4 | 4, 8, 12, 16 |

The concatenated output has five frames. Only indices [1,2,3] are exported and scored, corresponding to predicted +4,+8,+12. Predicted +16 is not exported/scored; realized +16 and a complete future GT latent are never used. The cadence mapping comes from the fixed training sampling interval, combined with the measured causal chunk trace.

Checks passed: first-frame bitwise prefix invariance, future-slot perturbation changing future frames but not the observation frame, and bitwise cache-reset replay. The indexing verifier itself uses zero realized future frames. [Exact runtime trace](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/residuals/DECODER_INDEXING.json).

RGB representation: each real camera image is bilinearly resized with antialiasing from lossless 256×256 uint8 to 224×224 float [0,1], then cameras are concatenated horizontally. Range clamping handles floating-point resize overshoot; it does not change policy preprocessing. Decoded RGB is clamped from [-1,1] and converted to the same float [0,1] grid, without JPEG or uint8 prediction quantization, registration, fitting or learned correction.

Frozen feature representation: the existing released policy VAE's scaled encoder mean [48,14,28]. Predicted and realized aligned float RGB enter identically after mapping to [-1,1]. Every individual frame has a separate encoder call resetting temporal history. No complete future clip or new backbone is used.

At each +4/+8/+12 timestamp, R is RMSE in RGB or feature space. R4_12=(R4+R8+R12)/3. M4 averages four **scalar residuals**, not four images or latent predictions. All models remain frozen.

## 4. Primary temporal statistics

| Representation | Signal | Pooled rho | Task-demeaned rho | AUROC | AP | Full20 rho |
| --- | --- | --- | --- | --- | --- | --- |
| rgb | R4 | 0.226665 | 0.176318 | 0.683608 | 0.926300 | 0.178020 |
| rgb | R8 | 0.208756 | 0.175797 | 0.706371 | 0.930626 | 0.172132 |
| rgb | R12 | 0.164933 | 0.169196 | 0.703221 | 0.931054 | 0.138151 |
| rgb | R4_12 | 0.201942 | 0.186918 | 0.707468 | 0.932411 | 0.166920 |
| vae | R4 | 0.156483 | 0.157003 | 0.619995 | 0.886475 | 0.111667 |
| vae | R8 | 0.176319 | 0.177719 | 0.684610 | 0.898756 | 0.177260 |
| vae | R12 | 0.187870 | 0.190157 | 0.693343 | 0.908343 | 0.203505 |
| vae | R4_12 | 0.189323 | 0.194805 | 0.682319 | 0.900258 | 0.182204 |

AP is non-interpolated average precision; AUROC/AP use -R with the fixed action-label threshold. No classifier or reliability-score threshold was fit.

Temporal conclusion: VAE feature association strengthens from R4 to R8 to R12 (rho 0.156→0.176→0.188; AUROC 0.620→0.685→0.693). RGB pooled rho instead declines (0.227→0.209→0.165); RGB AUROC rises to R8 and is nearly unchanged at R12. Thus **later observation is not uniformly more informative across representations or metrics**. Accumulated RGB R4_12 has AUROC 0.707 versus endpoint 0.703, a small descriptive difference, not a selected optimal method.

## 5. Per-task results and heterogeneity

Each task has three fixed episodes. Undefined classification metrics denote an all-reliable task, not a score of zero. Goal/task1 and Spatial/task2 contain no stale examples.

### rgb

| Task | n | Reliable fraction | R4 rho | R8 rho | R12 rho | R4_12 rho | R12 AUROC | R4_12 AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| libero_10/task0 | 64 | 0.921875 | 0.245513 | 0.098123 | -0.023855 | 0.073214 | 0.671186 | 0.694915 |
| libero_10/task1 | 60 | 0.916667 | 0.160711 | 0.140483 | 0.052403 | 0.124646 | 0.727273 | 0.767273 |
| libero_10/task2 | 92 | 0.739130 | 0.054960 | 0.049751 | 0.094616 | 0.051323 | 0.626838 | 0.601103 |
| libero_goal/task0 | 29 | 0.862069 | 0.007882 | -0.141872 | -0.225616 | -0.163054 | 0.600000 | 0.670000 |
| libero_goal/task1 | 19 | 1.000000 | 0.022807 | 0.347368 | 0.264912 | 0.300000 | undefined | undefined |
| libero_goal/task2 | 19 | 0.947368 | 0.124561 | -0.080702 | 0.045614 | -0.056140 | 0.944444 | 1.000000 |
| libero_object/task0 | 35 | 0.828571 | 0.402241 | 0.322129 | 0.211485 | 0.316527 | 0.758621 | 0.839080 |
| libero_object/task1 | 28 | 0.892857 | 0.395731 | 0.391899 | 0.278051 | 0.371648 | 0.826667 | 0.813333 |
| libero_object/task2 | 26 | 0.961538 | 0.238974 | 0.089915 | -0.078974 | 0.085812 | 0.920000 | 0.880000 |
| libero_spatial/task0 | 16 | 0.875000 | 0.164706 | 0.379412 | 0.229412 | 0.338235 | 0.892857 | 0.821429 |
| libero_spatial/task1 | 27 | 0.851852 | 0.444444 | 0.472527 | 0.510379 | 0.490842 | 0.869565 | 0.793478 |
| libero_spatial/task2 | 21 | 1.000000 | 0.144156 | 0.258442 | 0.188312 | 0.250649 | undefined | undefined |

### vae

| Task | n | Reliable fraction | R4 rho | R8 rho | R12 rho | R4_12 rho | R12 AUROC | R4_12 AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| libero_10/task0 | 64 | 0.921875 | 0.282692 | 0.093544 | -0.001145 | 0.152885 | 0.650847 | 0.647458 |
| libero_10/task1 | 60 | 0.916667 | 0.161267 | 0.150486 | 0.055293 | 0.133704 | 0.672727 | 0.690909 |
| libero_10/task2 | 92 | 0.739130 | -0.028867 | 0.014765 | 0.085569 | 0.016245 | 0.638480 | 0.599265 |
| libero_goal/task0 | 29 | 0.862069 | 0.128079 | -0.032020 | -0.136946 | 0.017241 | 0.680000 | 0.740000 |
| libero_goal/task1 | 19 | 1.000000 | 0.057895 | 0.392982 | 0.405263 | 0.321053 | undefined | undefined |
| libero_goal/task2 | 19 | 0.947368 | 0.170175 | -0.105263 | 0.077193 | -0.010526 | 0.888889 | 1.000000 |
| libero_object/task0 | 35 | 0.828571 | 0.422129 | 0.579552 | 0.533613 | 0.563866 | 0.850575 | 0.913793 |
| libero_object/task1 | 28 | 0.892857 | 0.374932 | 0.527094 | 0.438971 | 0.501368 | 0.906667 | 0.880000 |
| libero_object/task2 | 26 | 0.961538 | 0.120684 | 0.269060 | 0.193162 | 0.237607 | 0.960000 | 0.880000 |
| libero_spatial/task0 | 16 | 0.875000 | -0.047059 | 0.114706 | -0.014706 | 0.023529 | 0.678571 | 0.714286 |
| libero_spatial/task1 | 27 | 0.851852 | 0.528694 | 0.456654 | 0.576313 | 0.520757 | 0.902174 | 0.847826 |
| libero_spatial/task2 | 21 | 1.000000 | -0.177922 | 0.128571 | 0.174026 | -0.005195 | undefined | undefined |

R12 correlations are positive in 9/12 tasks in both representations; R4_12 correlations are positive in 10/12. This is not universal task-level reliability. Some perfect task AUROCs involve just one stale point and must not be read as robust separation.

LIBERO-10 contributes 216/436 transitions (49.54%). Supplemental descriptive checks, clearly separate from the unchanged primary analysis, show that the effect is not confined to that suite: excluding LIBERO-10 leaves 220 transitions, with primary AUROCs RGB R12=0.721943, RGB R4_12=0.741565, VAE R12=0.770041, VAE R4_12=0.781048. Goal-suite pooled correlations are weak or negative, whereas Object/Spatial are stronger. Excluding the sole failed episode still leaves primary AUROCs 0.670–0.710. These are sensitivity descriptions, not a basis for excluding data or choosing a new score. [All suite and sensitivity results](SUPPLEMENTAL_REVIEW.json).

## 6. Probe-seed stability

| Representation | Signal | Seed0 rho | Seed0 AUROC | Seed0 AP | Seed0 vs M4 rho | Pairwise seed rho range |
| --- | --- | --- | --- | --- | --- | --- |
| rgb | R4 | 0.231000 | 0.684085 | 0.925511 | 0.991158 | 0.976959–0.982806 |
| rgb | R8 | 0.215162 | 0.718158 | 0.936645 | 0.992568 | 0.976584–0.983560 |
| rgb | R12 | 0.161483 | 0.704128 | 0.930563 | 0.993331 | 0.977164–0.983789 |
| rgb | R4_12 | 0.203798 | 0.711382 | 0.933991 | 0.993623 | 0.979353–0.985240 |
| vae | R4 | 0.162888 | 0.609544 | 0.884262 | 0.987509 | 0.961533–0.975922 |
| vae | R8 | 0.179669 | 0.688523 | 0.901050 | 0.991496 | 0.964576–0.977584 |
| vae | R12 | 0.182149 | 0.693534 | 0.908257 | 0.992261 | 0.969535–0.981146 |
| vae | R4_12 | 0.193245 | 0.683417 | 0.901098 | 0.993073 | 0.969928–0.983658 |

| Representation | Signal | Seed0 rho vs e | Seed1 rho vs e | Seed2 rho vs e | Seed3 rho vs e |
| --- | --- | --- | --- | --- | --- |
| rgb | R4 | 0.231000 | 0.226296 | 0.221977 | 0.225200 |
| rgb | R8 | 0.215162 | 0.204644 | 0.203644 | 0.206172 |
| rgb | R12 | 0.161483 | 0.167580 | 0.160328 | 0.167399 |
| rgb | R4_12 | 0.203798 | 0.202023 | 0.195660 | 0.200572 |
| vae | R4 | 0.162888 | 0.144006 | 0.155369 | 0.156798 |
| vae | R8 | 0.179669 | 0.169353 | 0.172413 | 0.174710 |
| vae | R12 | 0.182149 | 0.190349 | 0.184613 | 0.192787 |
| vae | R4_12 | 0.193245 | 0.186600 | 0.188008 | 0.193111 |

All individual seed-pair and seed-versus-M4 values remain in [summary.json](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/summary.json). The four seeds give stable rankings; seed0 and M4 have similar primary classification performance. No best seed is chosen. Seed stability is not evidence of out-of-distribution calibration.

## 7. Observation-drift controls

Matching drift is distance from real offset-zero RGB/features to real +4/+8/+12; the accumulated drift is their arithmetic mean.

| Representation | Signal | Drift rho | Drift task-demeaned rho | AUROC using -drift | AP using -drift |
| --- | --- | --- | --- | --- | --- |
| rgb | R4 | -0.234335 | -0.184041 | 0.391792 | 0.830391 |
| rgb | R8 | -0.233001 | -0.188446 | 0.401575 | 0.826216 |
| rgb | R12 | -0.219030 | -0.178967 | 0.429444 | 0.840356 |
| rgb | R4_12 | -0.238200 | -0.188268 | 0.403675 | 0.828883 |
| vae | R4 | -0.231087 | -0.212219 | 0.370556 | 0.812114 |
| vae | R8 | -0.212422 | -0.220577 | 0.384825 | 0.812471 |
| vae | R12 | -0.218854 | -0.217669 | 0.386590 | 0.817410 |
| vae | R4_12 | -0.226540 | -0.230435 | 0.375376 | 0.811888 |

Simple drift has the opposite association sign: more motion can accompany a more reliable tail. Therefore AUROC below 0.5 for -drift does **not** mean drift has no information. Reversing the drift direction would give primary AUROCs approximately 0.571–0.625, still below the corresponding residual scores, but that is a post-hoc direction check, not a tuned baseline. Absolute drift correlations can exceed residual correlations. These univariate comparisons do not prove incremental predictive value conditional on drift.

## 8. Wrong-future pairing controls

For each representation, 32 global and 32 within-task derangements recompute d(prediction_i_seed, realized_j), with j≠i and the original e_i retained. No scalar-score shuffling is substituted.

| Representation | Signal | Correct rho | Global wrong rho mean | Within-task wrong rho mean | Correct demeaned rho | Within-task wrong demeaned mean | Correct AUROC | Global wrong AUROC mean | Within-task wrong AUROC mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rgb | R12 | 0.164933 | 0.028340 | 0.112813 | 0.169196 | -0.025607 | 0.703221 | 0.512336 | 0.613768 |
| rgb | R4_12 | 0.201942 | 0.031098 | 0.128386 | 0.186918 | -0.019714 | 0.707468 | 0.513492 | 0.608913 |
| vae | R12 | 0.187870 | 0.047374 | 0.121125 | 0.190157 | -0.022936 | 0.693343 | 0.516118 | 0.582391 |
| vae | R4_12 | 0.189323 | 0.053766 | 0.133413 | 0.194805 | -0.019719 | 0.682319 | 0.519518 | 0.580318 |

Correct primary AUROCs exceed the saved 95th descriptive percentile of both wrong-pairing scopes. Within-task mismatching retains some pooled association (task composition remains) while task-demeaned association falls near zero or negative. This supports prediction-specific, state-dependent information beyond simple task identity. It does not establish a calibrated reuse policy or causally show that changing the score changes success.

Full mappings, all four temporal signals, AP, and 5th/95th permutation percentiles are in summary.json. Those percentiles are descriptive control distributions, **not** confidence intervals for the primary effect.

## 9. Implementation paths, verification and costs

Frozen implementation paths:

- [Normal rollout and recorder integration](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/eval_libero_single.py).
- [Cached-K/V future probe](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/future_prior_probe.py) and [collection/RNG checks](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/future_prior_collection.py).
- [decode_prefix, frozen_frame_features, temporal_distances, verify_decoder_indexing](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/future_prior_e12.py).
- [collect_residuals and causal frame/label assembly](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/build_future_prior_e12_residuals.py).
- [summarize, mismatch_controls, load_verified and plots](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/analyze_future_prior_e12.py).
- [Source/pilot gates and orchestration](../future_prior_e12_pilot_20260921_v1/source_v2/experiments/libero/run_future_prior_e12_pipeline.py).

Collection, decoder/residual processing and analysis all returned zero. Their measured wall times were 1,612.60s, 994.21s and 136.25s, respectively. Logical normal Action-DiT NFE=4,720; extra Video-DiT probe NFE=1,888 including terminal plans; extra Action-DiT/prefill/text-embedding NFE=0. Offline residual analysis used 1,744 prediction decode calls, four indexing decode calls and 6,976 single-frame feature encodes. This is audit overhead, not measured online latency or a speedup.

The independent review uses [recheck_results.py](recheck_results.py) and [memory-bounded loader](streaming_loader.py). The loader changes only storage to disk-backed arrays for the local 8-GiB memory limit; frozen worker code and outputs are unchanged. The initial local review session ended without a retained result and is not counted as passed. The definitive bounded-memory run exited zero and passed all checks; see [numerical evidence and artifact hashes](NUMERICAL_RECHECK.json). Exact float32 labels were reproduced; the independent float64 check differed by at most 5.8586990370201875e-08, with identical threshold classifications. All M4 CSV rows equal the means of the corresponding four scalar seed residuals.

Review scope: source/artifact hashes; all raw proper-N10 inputs and four probe traces; 36-episode coverage; E12 endpoint equality; exact float32 action-label reproduction plus separate float64 check; residuals and drift reproduced from saved representations; independent rank/AUROC/AP; all seeds, tasks and actual used wrong-future pairs. GPU decoder/encoder models are **not independently rerun** during CPU review: their provenance is the frozen code, asset hashes and measured released-weight runtime trace.

All 12 worker plots were visually inspected. Labels and fixed threshold are correct, all task panels are populated, and there is substantial overlap between reliable/stale points. The pooled plots reuse two colors across 12 tasks; use the labeled per-task panels for unambiguous task identity. Per-task axes are independently scaled.

Experiment B's nine reviewed worker artifacts and reviewed English report were hash-checked unchanged; all 36 initial-state vectors and instructions match its fixed set. [Preservation and sensitivity evidence](SUPPLEMENTAL_REVIEW.json).

## 10. Deliverables and decision

- [Full worker completion marker](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/FULL_PIPELINE_COMPLETE.json).
- [Residual manifest and per-transition representation hashes](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/residuals/RESIDUALS_COMPLETE.json).
- [All statistics and saved permutations](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/summary.json).
- [M4 per-transition CSV](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/transitions_mean4.csv), [per-seed CSV](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/residuals/transitions_by_seed.csv).
- [Decoder indexing trace](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/residuals/DECODER_INDEXING.json).
- [rgb R4 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R4_vs_tail.png).
- [rgb R8 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R8_vs_tail.png).
- [rgb R12 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R12_vs_tail.png).
- [rgb R4_12 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R4_12_vs_tail.png).
- [vae R4 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R4_vs_tail.png).
- [vae R8 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R8_vs_tail.png).
- [vae R12 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R12_vs_tail.png).
- [vae R4_12 scatter](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R4_12_vs_tail.png).
- [rgb R12 per-task plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R12_per_task.png).
- [rgb R4_12 per-task plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/rgb_R4_12_per_task.png).
- [vae R12 per-task plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R12_per_task.png).
- [vae R4_12 per-task plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/analysis/vae_R4_12_per_task.png).

No direct prior reuse, lightly-noised initialization, refinement, adaptive sigma, dynamic N, trained classifier, threshold tuning, or residual-conditioned action execution was implemented. No safety, speedup or intervention-success claim is made.

Scientific decision: the full dataset supersedes the inconclusive one-episode pilot. It provides modest, seed-stable and pairing-sensitive evidence that causal future consistency at E12 contains information about the old action tail. Task heterogeneity and overlapping score distributions remain important. Following the requested direction, the next separately authorized work should test actual reuse/light refinement/full regeneration behavior with a fallback, not prolong residual-only auditing. C0 completion does not authorize that new intervention experiment.
