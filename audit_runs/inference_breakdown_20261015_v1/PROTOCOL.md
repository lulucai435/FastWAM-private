# RoboTwin single-inference time breakdown

User-authorized diagnostic; SCO GPU execution only. Original SR source and prior performance runs are immutable. Source/configs and cached selector are byte-identical snapshots of b_shared_perf_20261013_v2, verified before execution.

BF16 eager, batch 1, H32/N10, full Video prefill, original checkpoint, prototype bank, prompts, proprio and saved initial noise. Twelve reused real frozen states (episode_rank=1, early) match the previous benchmark. This is not a new SR evaluation.

1. Three warmup calls per method. Uninstrumented CUDA-synchronized wall time: 12 states x 3 repetitions x Full/legacy60/cached60/legacy30/cached30, interleaved with fixed seed.
2. Coarse CUDA-event ranges, no inner instrumentation: all 12 states x 2 repetitions x five methods. Image VAE, text encoding, proprio encoding, video prepare/prefill, selection/cache prepare, 10 Action-DiT steps, scheduler. Events are read after inference, with no per-range synchronization. These elapsed ranges may include CPU launch starvation, and are not pure GPU busy times. Remaining wall time is reported, not relabeled as CPU compute.
3. PyTorch CPU/CUDA profiler on the first three prespecified states, all five methods. record_function wrappers do not change tensor operations. Attribute exclusive device time of CPU operators to their innermost named range; do not sum inclusive nested ranges. Report kernel sums separately from wall latency and save gzip Chrome traces. Verify attribution against trace kernel/memcpy/memset totals and report GPU busy interval union/idle span. Do not treat profiler wall latency as production latency.
4. Record runtime attention shapes, strides, masks and kernel names. Distinguish mixed SDPA (the pruned part), self QKV/O projections, context Q/O and K/V projections, context SDPA, MLP, RoPE, norms/gates, KV assembly, and other work. Check instrumented vs uninstrumented real actions numerically before accepting results.

No training, new calibration, compiled paths, custom kernels or production changes. Selection and original masks unchanged. Cold model loading, upstream camera preprocessing and simulator execution are outside model-call scope. All reports are generated on the SCO worker.
