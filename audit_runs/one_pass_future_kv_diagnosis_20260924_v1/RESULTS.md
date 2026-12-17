# Compiled current-KV discrepancy: diagnostic results

## Conclusion

Job `pt-ufdawa4g` succeeded. In the tested frozen state, **future-noise content
does not change current KV or actions** when the joint input shape is held fixed.
The evidence points to shape-dependent compiled numerical behavior, with
low-precision fusion/cast handling strongly implicated, rather than current
tokens attending to future noise.

Setting `torch._inductor.config.emulate_precision_casts=True` in a diagnostic
recompile makes current-only and joint current KV **bitwise identical in all
30 layers**. This is not yet an accepted production fix: it also changes the
original current-only baseline, and corrected actions, latency, and rollout SR
were not measured. The precise first offending operator/kernel is not proven.

## Setting and provenance

- One frozen LIBERO Long state: task 0, episode 0, planning state 0; zero rollouts.
- Same released checkpoint and observation/conditioning, BF16, H32, Action N10,
  flow shift 5. Current-only has 98 video tokens; joint has 294 tokens, with
  current tokens at positions 0–97 and two future-noise slots after them.
- `first_frame_causal` is enabled. Current cannot attend to future tokens;
  future tokens can attend to current. Action-DiT consumes the current-only KV slice.
- H100 80GB HBM3; PyTorch 2.7.1+cu128; CUDA 12.8. TF32 matmul disabled.
- One SPOT GPU in `computing-cluster-01e`, both `/data` and `/share` mounted,
  zero retries. Completed 2026-09-24 23:58:58 +08:00.
- Frozen production source SHA256:
  `ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
- Frozen diagnostic harness SHA256:
  `902b2e1f9326375b35471e6c3238770c3a10b6cc70628fa4a63cd297c347b4e4`.

## Results

“Max KV relative L2” is the maximum over current K and V in all 30 layers,
relative to the comparator in that row. Zero means bitwise equality here.

| Comparison | Max KV relative L2 | Action RMSE | Interpretation |
|---|---:|---:|---|
| Original compiled joint vs current-only | 0.010078687 | 0.002455819 | Discrepancy reproduced; action RMSE exceeds the previous 0.001 limit |
| Joint noise seed 72 vs seed 71 | 0, exact | 0, exact | No observed dependence on noise content |
| Joint zero noise vs seed 71 | 0, exact | 0, exact | Same conclusion with a non-random replacement |
| Repeated joint seed 71 | 0, exact | 0, exact | Stable replay |
| Current-only after joint vs initial current-only | 0, exact | 0, exact | Stable reversed execution order |
| Fresh default full-core recompile: joint vs current-only | 0.009987189 | Not tested | Gap persists; exact joint numerics vary across compilation histories |
| Preserve precision casts: joint vs current-only | 0, exact | Not tested | Full current-KV equality restored in this state |
| Preserve precision casts: current-only vs original current-only | 0.016590254 | Not tested | Intervention does not preserve the original baseline |

The first saved divergent current KV is at **layer index 1** (the second block);
layer index 0 KV is exact. This localizes the divergence interval, not a specific
operation: first-block attention/post-processing and second-block KV construction
are still inside that interval.

The diagnostic current-only KV and action reproduce the historical audit exactly.
The newly compiled joint does not: its action differs from the historical joint
by RMSE 0.002074430. Consequently, this run reproduces the failure class, not the
historical joint bit pattern. Within this run, changing noise and replay order
does not change that pattern.

## Operator and compiler evidence

1. **Original graph, fixed-shape tests:** all 60 current K/V tensors and the
   action tensor are exact for both noise replacements and repeated execution.
   This directly supports the intended causal isolation for this state; it is
   stronger evidence than comparing summary errors from two noise seeds.
2. **Instrumentation is not faithful to the original compiled graph.** All 54
   recorded current-prefix intermediates across the first two blocks match
   between instrumented current-only and joint runs. However, instrumented KV
   differs from original KV (maximum relative L2 0.011080222 for current-only,
   0.011060944 for joint). Returning intermediates changes compilation/fusion.
   These probes cannot identify the original graph's first divergent operator.
3. **Matched-input isolated operators:** automatic-backend attention in the first
   two blocks is exact across 98/294-token variants, in eager and compiled modes.
   Isolated norm1, self-output projection, cross-query/output projections, both
   FFN linears, and GELU are also exact. Inputs come from the instrumented graph,
   so these results do not exonerate every corresponding original fused kernel.
4. **Isolated compiled math attention** does show shape-dependent differences
   (relative L2 0.001252954 and 0.000941463 for the two layers). Eager math attention
   is exact. Production profiling instead records memory-efficient CUTLASS
   attention, so the isolated math result is not the production root cause.
5. **The full-core `math_sdpa` intervention is inconclusive/ineffective.** Despite
   entering the MATH context, its generated code still contains 116
   `_scaled_dot_product_efficient_attention.default` calls across the two emitted
   graphs. Its outputs exactly match the original graph. It must not be presented
   as an actual production backend-switch experiment.
6. **Precision-cast intervention:** the original full prefill implementation is
   recompiled without instrumentation. Enabling `emulate_precision_casts` removes
   every current-KV discrepancy. Generated Triton code contains explicit
   BF16→FP32 round trips absent from the default graph; for example, the GELU
   kernel adds `tmp18 = tmp17.to(tl.bfloat16)` followed by conversion to FP32.
   This verifies that the intervention changes rounding boundaries. It does not
   prove that GELU is the original offending operator, nor distinguish every
   possible fusion/tiling consequence of the setting.

In short: a causal attention mask constrains information flow, but does not force
two differently shaped compiled graphs to have identical finite-precision
execution. This experiment supports that distinction directly. Generalization
to other states and a uniquely identified originating kernel remain open.

## Code and raw evidence

- Frozen production: `../one_pass_future_kv_20260924_v1/source_v1/src/fastwam/models/wan22/`.
  `fastwam.py:1042` enforces the mask mode; `fastwam.py:1119` prepares joint noise;
  `mot.py:520` runs `_prefill_video_cache_tensor_core`; attention and post-block
  paths use `_build_expert_attention_io` and `_apply_expert_post_block_tensor`.
- Frozen diagnostic: `frozen_v1/run_diagnosis.py`, function `diagnose`;
  intermediate probe: `frozen_v1/diagnostic_core.py`, `InstrumentedPrefill`.
- Raw output root: `/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1`.
  Primary records: `DIAGNOSIS_RESULT.json`, all 33 `.pt` artifacts listed there,
  `production_prefill_trace.json`, `worker.log`, and `compiler_cache.tar.gz`.
- Compiler debug root under raw output:
  `compiler_debug/torch_compile_debug/run_2026_09_24_23_49_38_711941-pid_35/torchinductor`.
  Default prefill graphs: `model__0_inference_0.0` and `model__2_inference_2.2`.
  Precision-cast graphs: `model__34_inference_21.21` and `model__35_inference_22.22`.
  Relevant GELU definitions in their `output_code.py` files begin at lines
  743, 819, 851, and 931, respectively.
- Local collection: `collect_diagnosis.py` independently hashes all saved tensor
  files and seven frozen harness files, reloads tensors, and recomputes the noise,
  order, instrumentation, isolated-operator, and intervention comparisons.
  Results: `COLLECTION_VERIFIED.json`. Boolean equality/counts are checked exactly;
  scalar metric tolerance is 1e-12 relative / 1e-15 absolute for CPU reduction order.

## Disposition

Diagnostic execution is complete; exact operator attribution is incomplete.
No production setting, acceptance limit, or frozen source was changed. No new
GPU job was submitted. A proposed fix would require separate multi-state action
equivalence and timing validation, including an explicit baseline policy choice.
The loop-cluster-operations workflow was used to verify job completion, resolved
resources, immutable inputs, and collected artifacts.
