# Experiment C0 — E12 Pilot Results

## Verdict and scope

The implementation and causal-data checks passed. This single-episode pilot does **not** establish a stable, useful action-tail reliability signal. It also cannot establish failure of the method across the intended dataset.

Job `pt-331r10iv` succeeded on 2026-09-21 at 14:20:44 +08:00, with zero retries. It ran one fixed episode: `libero_10/task0/initial_state0`, “put both the alphabet soup and the tomato sauce in the basket.” The episode succeeded and produced 26 planning calls and 25 valid consecutive transitions. This is **1/1 pilot success, not the matched 36-episode E12 SR**. There were 306 executed control actions (30 initial wait actions excluded), including a final six-action terminal prefix.

The full C0 objective remains incomplete. The pilot must not be pooled into the formal 36-episode analysis.

## Fixed protocol and causal evidence

Normal policy: released checkpoint, H=32, N=10, sigma shift=5, seed=42, compiled Action-DiT, normal binarized gripper, no action ensemble, 30 initial wait steps. E=12 is the only control-protocol change. The probe reuses cached observation K/V and conditioning, with fixed probe seeds 0,1,2,3 and one-shot prediction zhat=epsilon-vhat at sigma=1. No residual controls executed actions.

The primary action label is normalized-action RMSE between old[12:16] and new[0:4]. The secondary full-tail label compares old[12:32] with new[0:20]. Reliability is fixed at K4 error < 0.1; classification uses score=-R. No threshold, seed, representation, or sign was selected from the results.

The actual released-weight `VideoVAE38_` decoder emitted one RGB frame for the observation slot and four for the future slot. At the fixed training cadence, these are offsets [0,4,8,12,16]. Only decoded indices [1,2,3], corresponding to [+4,+8,+12], were exported and scored. No realized +16 image or complete future ground-truth latent entered the primary scores.

Runtime checks passed: the observation frame was bitwise invariant to the future slot; perturbing the future slot changed future RGB but not observation RGB; resetting decoder caches reproduced outputs bitwise. The decoder-indexing test itself used zero realized future frames. See [runtime decoder evidence](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/residuals/DECODER_INDEXING.json).

Real observations are lossless two-camera uint8 images, independently resized with bilinear antialiased interpolation to 224×224, clamped to float [0,1], and horizontally concatenated. Decoded RGB is mapped to the same float [0,1] grid without uint8 quantization. Feature distances use the released, frozen policy VAE scaled mean with shape [48,14,28]. Each predicted or realized frame is independently encoded from the same aligned RGB representation, resetting temporal history for every frame. This is a single-frame representation, not a complete future latent.

R4, R8 and R12 are timestamp-specific RMSE. R4_12 is their arithmetic mean. Primary M4 results average four scalar seed residuals, not images or latent predictions.

## Primary results

There are 22 reliable and three stale transitions (reliable fraction 0.88). K4 mean=0.077047, median=0.034278; full20 mean=0.108032. The transitions come from one trajectory and are not 25 independent episodes. AP must be interpreted against the high positive-class prevalence, not against 0.5.

| Representation | Signal | Pooled rho | Task-demeaned rho | AUROC | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| rgb | R4 | 0.110000 | 0.110000 | 0.515152 | 0.905368 |
| rgb | R8 | -0.060000 | -0.060000 | 0.530303 | 0.892020 |
| rgb | R12 | -0.173077 | -0.173077 | 0.484848 | 0.901208 |
| rgb | R4_12 | -0.071538 | -0.071538 | 0.560606 | 0.917543 |
| vae | R4 | 0.290769 | 0.290769 | 0.500000 | 0.894159 |
| vae | R8 | 0.061538 | 0.061538 | 0.500000 | 0.897315 |
| vae | R12 | 0.011538 | 0.011538 | 0.500000 | 0.897315 |
| vae | R4_12 | 0.114615 | 0.114615 | 0.500000 | 0.897315 |

Because only one task is present, per-task and task-demeaned correlations equal pooled correlations; this is not evidence of cross-task robustness.

Temporal information does not strengthen toward replanning in this pilot. R4 correlations exceed R8/R12 for both representations. The endpoint correlations are negative for RGB and approximately zero for VAE features; classification is near chance. These observations do not justify selecting R4 after seeing the results.

## Seed0 and seed stability

| Representation | Signal | Seed0 rho | Seed0 AUROC | Seed0 AP | Seed0 vs M4 rho | Pairwise seed rho range |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| rgb | R4 | 0.073846 | 0.515152 | 0.898929 | 0.994615 | 0.983077–0.996154 |
| rgb | R8 | -0.003846 | 0.560606 | 0.905253 | 0.990000 | 0.970000–0.993077 |
| rgb | R12 | -0.170769 | 0.500000 | 0.903334 | 0.997692 | 0.986154–0.995385 |
| rgb | R4_12 | -0.068462 | 0.530303 | 0.900877 | 0.990769 | 0.975385–0.993846 |
| vae | R4 | 0.296923 | 0.454545 | 0.858553 | 0.982308 | 0.951538–0.983846 |
| vae | R8 | 0.138462 | 0.530303 | 0.908228 | 0.992308 | 0.983077–0.992308 |
| vae | R12 | 0.038462 | 0.515152 | 0.903809 | 0.993077 | 0.964615–0.980769 |
| vae | R4_12 | 0.129231 | 0.484848 | 0.889740 | 0.994615 | 0.988462–0.993077 |

Seed ranks are stable, but stable scores are not necessarily useful scores. All per-seed label correlations, individual pairwise correlations, and full20 correlations remain in [summary.json](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/analysis/summary.json); no best seed is selected.

## Drift and actual wrong-future controls

Drift compares the realized observation at each offset with the realized observation at offset zero, in the same RGB/feature representation.

| Representation | Signal | Drift rho | Drift AUROC |
| --- | --- | ---: | ---: |
| rgb | R4 | 0.023077 | 0.545455 |
| rgb | R8 | -0.120769 | 0.666667 |
| rgb | R12 | -0.243077 | 0.696970 |
| rgb | R4_12 | -0.125385 | 0.666667 |
| vae | R4 | 0.026923 | 0.636364 |
| vae | R8 | -0.146154 | 0.681818 |
| vae | R12 | -0.184615 | 0.712121 |
| vae | R4_12 | -0.160000 | 0.651515 |

Wrong-future controls recompute distances against another transition's realized future, retaining the action label of the source prediction. Each scope uses 32 derangements with no self-pairs. These are actual mismatched RGB/feature distances, not shuffled scalar scores.

| Representation | Primary signal | Global wrong rho, mean | Global wrong AUROC, mean | Within-task wrong rho, mean | Within-task wrong AUROC, mean |
| --- | --- | ---: | ---: | ---: | ---: |
| rgb | R12 | -0.056178 | 0.599432 | -0.081418 | 0.550189 |
| rgb | R4_12 | -0.005409 | 0.621212 | -0.030793 | 0.577652 |
| vae | R12 | 0.017139 | 0.573390 | -0.009615 | 0.553030 |
| vae | R4_12 | 0.055697 | 0.610322 | 0.034832 | 0.586174 |

Correct pairing does not substantially outperform the wrong-pair controls here. It also does not outperform matched observation drift in primary AUROC. With only one task, global and within-task controls have the same donor constraint; their numerical differences reflect different random derangements, not a task-composition contrast. Full mappings and descriptive 5th/95th percentiles are saved in summary.json; those percentiles are not confidence intervals.

## Verification, provenance, and cost

The [independent recheck](recheck_results.py) passed and its [evidence record](RESULT_RECHECK.json) binds the reviewed worker artifacts by SHA256. It verifies all raw-plan records and E12 endpoint alignment, exactly reproduces float32 action labels, independently calculates ranks/AUROC/tie-group AP, checks seed and task summaries, and directly recomputes every mismatched pair used by the saved controls.

A preliminary verifier compared float32 producer labels with independent float64 arithmetic at an excessively strict tolerance. Only verifier dtype handling was corrected: exact float32 reproduction is now required, and a separate float64 check is retained. Maximum float64 label difference was 2.6349800730240958e-08, with identical reliability classifications. Worker labels, residuals and statistics were not changed.

This review did not independently rerun GPU decode/encode. Model provenance relies on the verified frozen implementation, raw probe evidence, asset hashes and measured released-weight decoder trace. All 12 plots were visually reviewed: axes, threshold and points are consistent; pilot per-task figures have one occupied panel and unused panels, not evidence of 12 evaluated tasks.

Submitted source: `source_v2/`, 213 files, content SHA256 `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`. The original preparation snapshot is retained. Frozen CPU tests: 78 passed, one optional historical fixture skipped. V2's preprocessing clamp fixes floating-point resize overshoot outside the declared RGB range; it does not modify policy actions.

Actual worker: NVIDIA H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8. Job runtime was 584 seconds. Collection took 311.20 seconds, decoder/residual computation 96.81 seconds, and analysis 25.70 seconds; these stage times exclude some startup/setup and are not a deployment-latency measurement.

Logical rollout counts: 260 normal Action-DiT evaluations; 104 extra Video-DiT probe evaluations, including terminal-plan probes; zero extra Action-DiT, observation prefill or text-embedding evaluations. Residual processing used 100 prediction decode calls, four indexing decode calls and 400 independent single-frame feature encodes. These are audit costs, not a speedup claim.

Relevant frozen implementation:

- [RGB conversion, decode_prefix, frozen_frame_features and verify_decoder_indexing](source_v2/experiments/libero/future_prior_e12.py).
- [Probe collection and observation recorder](source_v2/experiments/libero/future_prior_collection.py).
- [Raw-plan validation, labels and residual assembly](source_v2/experiments/libero/build_future_prior_e12_residuals.py).
- [Statistics, seed/drift/wrong-pair controls and plots](source_v2/experiments/libero/analyze_future_prior_e12.py).
- [Source/assets gates and finite phase orchestration](source_v2/experiments/libero/run_future_prior_e12_pipeline.py).

## Artifacts and remaining work

- [Worker runtime/configuration and asset hashes](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/runtime.json).
- [Untouched worker completion marker](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/PILOT_COMPLETE.json).
- [Per-transition M4 results](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/analysis/transitions_mean4.csv).
- [Per-seed results](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/residuals/transitions_by_seed.csv).
- [Residual manifest, raw-source hashes and cost counters](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/residuals/RESIDUALS_COMPLETE.json).
- [All statistics and plot inventory](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/analysis/summary.json).
- [RGB endpoint plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/analysis/rgb_R12_vs_tail.png), [feature endpoint plot](/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1/analysis/vae_R12_vs_tail.png).
- [Original requested deliverables](../../docs/FUTURE_PRIOR_E12_C0_REQUEST.md).

Next is the unchanged formal dataset: four suites × tasks 0/1/2 × initial states 0/1/2 = 36 episodes, retaining failures and excluding this pilot from pooled results. A separate exact-target authorization is required before submission. The formal run must supply matched E12 SR, multi-task controls and the final scientific review.

No adaptive prior, direct tail reuse, refinement, adaptive sigma, dynamic N, trained classifier or action intervention has been introduced. Experiment B outputs remain separate and unchanged. Neither successful execution nor residual correlation establishes safe tail reuse or policy speedup. Only if the full E12 evidence supports a stable causal signal should the next separately authorized stage test reuse/light refinement/full regeneration; dynamic N is not this branch's research target.
