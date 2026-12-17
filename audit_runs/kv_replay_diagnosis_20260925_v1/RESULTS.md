# KV replay diagnosis: results

## Outcome

Job `pt-wiebllrm` SUCCEEDED on 2026-09-25 at 20:10:30 +08:00, after 26 minutes of runtime. All four cases completed on one NVIDIA H100 80GB HBM3, using PyTorch 2.7.1+cu128 / CUDA 12.8, with zero retries. Both authorized AFS mounts were verified through SCO. Actual completed work: 44 joint prefills, 12 cached-action probes, 560 Action-DiT evaluations, zero environment steps, zero training steps.

**The mismatch is not explained by different action seeds or input Gaussian noise. There are two observed reproducibility problems: upstream KV variation and an independent Action-DiT compiled execution difference.** One concrete Action-DiT code-generation difference has been identified: padding its final seven-dimensional projection to eight dimensions versus computing seven dimensions directly. The exact upstream KV operator responsible remains unresolved.

This job diagnoses the same state that failed in `pt-gfoemmuj`; it cannot reconstruct that failed process's exact output because that process did not save it. No model fix, tolerance relaxation, cache merge, or environment rerun was performed.

## Setting

Two frozen states from LIBERO_10 task0 / episode0: plan0 for warmup and prefix calls, plan1 for the diagnostic target. Pinned production source/checkpoint, BF16 compiled inference, `first_frame_causal`, H32 / N10 / sigma shift5, action seed42, future seeds71–74.

Four sequential fresh processes used separate compiler caches: recovery-order and historical-order, each repeated twice. Historical order restores the logical state0/future-seed prefix before state1; recovery order evaluates state1 immediately after the same three warmups. It does not reconstruct every allocation or serialization event of the original job.

## Results for the target state

Errors are over all 224 normalized action components (32 actions × 7 dimensions), relative to the successful historical extraction. Layer indices are zero-based. All four production-action maximum absolute errors are 0.0078125.

| Case | Action RMSE vs old | Changed components | First different current/future KV layer | Old-KV compiled probe RMSE vs old action |
|---|---:|---:|---:|---:|
| recovery_0 | 0.001312877 | 71 / 224 | 1 / 1 | **0 (exact)** |
| historical_0 | 0.001930868 | 91 / 224 | 1 / 1 | 0.001862176 |
| recovery_1 | 0.001797662 | 97 / 224 | 29 / 29 | 0.001862176 |
| historical_1 | 0.001930868 | 91 / 224 | 1 / 1 | 0.001862176 |

Within every process, first/repeat/step-traced/after-prefix calls have exactly identical action, current KV, and future1 KV. The new-KV manual Action-DiT replay matches its corresponding production action and all ten recorded step inputs/velocities exactly. Thus the cached-action probe is faithful for these cases, despite creating one additional compiled graph for the cache layout.

All input gates passed: image/proprio hashes, conditioning hash, observation latent, actual initial action noise/flow state, timesteps/deltas, future noise, NFE, and unchanged global RNG states. Cross-process saved conditioning, masks, latents and sampling inputs were also compared directly and are exact.

## Localization

### 1. Upstream KV variation is real

The current/future1 KV tensors from recovery_0, historical_0 and historical_1 are identical to each other, but differ from the old extraction starting at layer1. Recovery_1 instead matches the old extraction through layer28 and first differs at layer29.

At the audit's fixed layer19/V, the first group has relative-L2 error 0.008052479 for current and 0.012171943 for future1 versus the old extraction. Recovery_1 is exact at layer19/V. Therefore this is not merely a final action serialization mismatch, and mixing independently regenerated caches into the old audit remains unjustified.

The normalized generated video-prefill source is the same in all four processes after removing kernel-path comments and canonicalizing commuted Boolean mask operands. That does **not** establish identical lower-level kernels, library algorithm selection, or execution. No internal block activations or final compiled GPU binaries were captured to prove a unique upstream operator cause.

### 2. Action-DiT has a separate execution-path difference

Recovery_0 and historical_0 have exactly the same current/future1 KV but different actions. Moreover, feeding the same archived old KV to all four Action-DiT probes reproduces the old action exactly only in recovery_0. The other three agree with each other but not with the old action.

For these old-KV probes, the initial Action-DiT input and timestep are exact, but the first predicted velocity already differs between the two groups: 59 / 224 components, RMSE 0.003067962, max absolute error 0.015625. The discrepancy therefore starts before any later sampling-step divergence.

Inspection of the archived generated source reveals a material difference in both the production and manual-replay Action-DiT graphs:

- Recovery_0 pads the final head's weight from [1024,7] to [1024,8], pads the bias, computes [32,8], then returns a seven-column view with stride (256,8,1).
- The other three processes directly compute [32,7] and return stride (224,7,1).

This is the final linear projection (`ActionDiT.head`), not a change to the requested seven-dimensional action space. In the installed PyTorch source, `torch/_inductor/fx_passes/pad_mm.py::should_pad_addmm` calls `should_pad_bench`; its default timing comparison in `should_pad` selects padding when the measured original time exceeds padded time by a factor of 1.1. Therefore fixing model/noise seeds does not by itself fix this benchmark-based compilation choice. The actual per-process timing decisions were not archived.

The matching output groups and differing head code provide strong localization of the Action-DiT discrepancy. They are not a controlled forced-padding intervention, nor proof that padding explains the upstream KV variation. Eager replay is identical across the four processes but differs from the old compiled action (RMSE 0.003805433); it is not a drop-in exact-replay fix.

### 3. Logical prefix order is not a sufficient explanation

Executing the prefix within a process does not change its state1 result. The two recovery-order replicates differ from one another, while the historical-order replicates agree. These four cases do not support blaming the missing prefix alone, or declaring a universally deterministic order effect.

## Verification and evidence

`collect_results.py` independently reloads the artifacts on CPU, verifies all 28 tensor-file hashes and compiler-archive/inventory hashes, recomputes target-state action and all-layer KV differences, checks within-process exact repeats, checks ten-step probe fidelity, and compares all six process pairs. It finished with `COLLECTION_VERIFIED 28 560`; machine-readable results are in `COLLECTED_RESULTS.json`.

Only recomputation of floating-point summary reductions permits CPU rounding differences (relative tolerance 1e-12, absolute 1e-15). Tensor equality, changed-element counts, and replay acceptance were not relaxed. This is not permission to merge any mismatched cache.

Raw outputs: `/data/ckpt/FastWAM/audits/20260925_kv_replay_diagnosis_v1/{recovery_0,historical_0,recovery_1,historical_1}`. Each case contains saved production/probe tensors, step traces, runtime/configuration, counts, generated compiler sources, and `DIAGNOSIS_COMPLETE.json`.

The remaining diagnostic step would separately control head-padding choice and capture upstream per-block intermediates/kernel decisions. Any further GPU job needs a new explicit authorization. The complete 372-transition specificity audit remains unfinished; these diagnostic outputs have not been merged into it.
