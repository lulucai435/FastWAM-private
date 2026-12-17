# Fast-WAM Action-DiT block skipping audit — preparation status

**Partial GPU results available: a4 job `pt-f8tcebyi` FAILED after10 completed methods. See [measured partial report](attempts/a4_01e02/REPORT.md). Full Eager/Compile/Graph/Compile+Graph and all6 Eager skip cases completed;6 strong-mode skip cases remain. Failure cause is unconfirmed.**

The experiment is isolated in this directory. Production `src/`, model weights, prior Video-KV data, and SR results are unchanged. The benchmark requires `--enable-block-skipping-audit`.

## Code audit

- The release configuration has **30 Action-DiT blocks**, hidden dimension 1024, FFN dimension 4096, 24 attention heads with head dimension 128. The worker verifies the loaded module count. H=32 and N=10 give 300 block invocations.
- `FastWAM.infer_action` encodes the input image, encodes the prompt, appends proprioception, prepares video tokens and masks, calls `MoT.prefill_video_cache_tensor` once, constructs the original sigma schedule, calls `_denoise_action_with_video_cache` ten times, applies the original scheduler update after each call, and returns CPU float32 actions.
- Each denoiser calls `ActionDiT.prepare`, the MoT action block loop, and `ActionDiT.post`. The actual block computation is assembled in `MoT._forward_action_with_video_cache_tensor_core`, rather than calling `DiTBlock.forward`. It includes modulation/norm, QKV and RoPE, mixed video/action SDPA, output projection and gate, text cross-attention, then FFN and gate.
- The block path has no persistent mutable state in eval mode. Parameters and video K/V are read-only. The experimental residual cache is local to one ten-step loop; step one executes and initializes every layer. Cache updates compute `output-input`; skipped layers compute `current_input+last_residual`. Bypass makes no tensor operation at a skipped layer.
- Existing `compile_action_infer=True` compiles video prefill and the single action denoiser with `reduce-overhead, fullgraph=True`. It marks graph steps and clones compiled prefill outputs to protect graph-owned buffers. An existing VAE video-encoding helper uses the cudagraphs backend; the action path's image encoding helper uses normal VAE encode.
- Whole-model fullgraph support is **not assumed**: prompt tokenization is host work, text output zero-padding uses a tensor-valued slice boundary, input noise begins on CPU, and action output returns to CPU. Those are outside the new capture scope. Action preparation allocates time embeddings, attention concatenations, and norm/RoPE intermediates. Shape-sensitive inputs include context length, camera latent tokens, horizon, and cache tensors. The actual worker records graph breaks/compile errors instead of inferring compatibility from code inspection.
- RoPE uses float64/complex intermediates before returning to the hidden dtype. This may constrain compiler optimizations; it is preserved exactly. BF16 refers to the model/input precision, not a claim that every internal operation is BF16.

## Frozen-source and input provenance

The source/config snapshot is copied from the successful `inference_breakdown_20261015_v1/source` experiment to reproduce its Full baseline. `source_manifest.json` hashes all 82 snapshot files. Its recorded current repository HEAD is `7faa71108368fbb3b6885649f112af607427a2d4`; the hashes, not HEAD alone, identify the actual experimental source.

`INPUTS.json` is the original input manifest. The same 12 states are selected by `episode_rank==1` and `rollout_phase=='early'`, preserving prompt, proprioception, image, and initial action noise. Input/checkpoint hashes are checked on the worker. Model and dataset paths are retained from the previous execution manifest.

The previous H100 job `pt-ek50so5c` was re-described read-only and remains SUCCEEDED. It used profile `loop`, workspace `share-space-01e`, pool `computing_cluster_01e`, one `N6lS.Iu.I10.1` GPU worker, the versioned image recorded in `submission_plan.json`, and `/data` plus `/share` AFS mounts. Allocation of the same GPU UUID cannot be guaranteed; actual hardware and driver are verified for the new job.

The local session has no `/dev/nvidia*`; `nvidia-smi` cannot communicate with the driver, and PyTorch 2.7.1+cu128 reports CUDA unavailable (error 304). The prescribed host-library environment exports were applied before Python. Local timings cannot satisfy the H100 measurement protocol.

## Fixed schedules

| Nominal eligible skip | Skipped / eligible | Skipped / total | Full blocks | Cached reads | Cached updates |
|---|---:|---:|---:|---:|---:|
| 0% | 0/270 | 0/300 | 300 | 0 | 0 for Full |
| 25% | 68/270 | 68/300 (22.67%) | 232 | 68 | 232 |
| 50% | 135/270 | 135/300 (45.00%) | 165 | 135 | 165 |
| 75% | 203/270 | 203/300 (67.67%) | 97 | 203 | 97 |

`skip_schedule.json` contains every step×layer Boolean mask. Per-step quotas are rounded by cumulative error diffusion, then assigned through a coprime layer permutation with a step-dependent rotation. No step is removed; all ten scheduler steps remain. Bypass and Cached use exactly the same masks. Schedules are fixed before any GPU timing.

## Execution and measurement protocol

1. Full-Eager calls the original inference method. Verify exact agreement of the adapted eager loop on all states and zero-skip experimental block paths on a real state before accepting measurements.
2. Full-Compile compiles the original single-step action denoiser with `fullgraph=True, dynamic=False`, disabling implicit Inductor CUDA Graphs to isolate Compile. Full-CUDAGraph explicitly captures all ten original action steps, including scheduler updates. Compile+Graph captures the compiled step loop if supported.
3. Upstream Image VAE, text encoder, video preparation and prefill remain original in every mode. Every reported wall measurement covers the complete model-call boundary, including the returned CPU action tensor.
4. Graph buffers receive **all** live tensors on every replay: initial action state, context/mask, every video K/V tensor, attention mask, and schedule tensors. Shape signatures are warmed before timing. Capture during timing is rejected. Separate changed-noise and changed-observation checks compare graph output to eager execution of the same variant.
5. Three warmups for each of 12 states; five synchronized wall repetitions per state; randomized state order. A separate two-repetition event pass measures the entire action loop. That action scope includes scheduler work and graph input copies, and is slightly broader than the historical denoiser-only 252.219 ms. Instrumented wall is also saved to expose perturbation.
6. Record shape, finite outputs, max/mean absolute difference, and RMSE. Optimized Full eligibility provisionally requires per-state max≤0.25 and RMSE≤0.02 in normalized actions; actual values remain visible. This is not a task-success guarantee. Repeat-output equality checks detect cache leakage. Skipping error is descriptive, not a schedule-selection criterion.
7. Test both skipping variants at all three fractions in Eager; repeat all six in the fastest numerically accepted Full execution mode. Each method runs in a fresh subprocess, with compiler-cache reuse on disk and bounded setup time. Failures and timeouts remain explicit.
8. Aggregate mean/median/P90, compile diagnostics, setup/capture time, and memory peaks. Plot full model wall and Action-DiT elapsed versus actual skips. A provisional ≥10% wall reduction versus strong Full is a screening GO threshold; final interpretation must examine variability and missing modes. No bottleneck claim follows merely from wall-minus-kernel-sum arithmetic.

## Reproduction

The worker validates actual H100 hardware and uses the previous runtime dependencies and model paths:

```bash
timeout --signal=TERM --kill-after=60s 10800 \
  bash /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/worker.sh a1
```

`run_audit.py` executes the ordered benchmark and writes each method under `attempts/a1/<method>/`. It then creates `REPORT.md`, `latency_results.csv`, `action_latency_results.csv`, `summary.csv`, `numerical_checks.csv`, `runtime_config.json`, and two PNG plots in `attempts/a1/`. Source schedule and manifests remain at the experiment root. A new attempt name is mandatory; existing results are never overwritten.

## Verification and remaining work

The three CPU semantic tests in `test_runtime.py` pass: schedule counts/distribution, exact bypass/residual arithmetic plus cross-chunk reset over changing inputs, and inference-loop adaptation. Python AST parsing and shell syntax checks pass. These are implementation checks, **not GPU performance or numerical validation**.

Pending: run the finite H100 job, reproduce/investigate Eager latency, inspect compiler/graph validity, obtain all per-state measurements, review strong-baseline skipping results, generate and audit plots/tables, and write the evidence-based GO/NO-GO conclusion. No empty or synthetic latency CSV is supplied as a substitute for these measurements.

Additional authorized pool task: `pt-f8tcebyi` on `computing-cluster-01e-02`, same1GPU/8CPU/128GiB and finite limits, independent `attempts/a4_01e02` output. Initial verified state QUEUEING with0 allocated replicas. Existing `pt-ggup14eq` is retained.
