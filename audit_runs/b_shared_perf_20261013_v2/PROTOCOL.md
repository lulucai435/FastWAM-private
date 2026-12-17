# Second cache optimization: Full-compatible KV layout and shared mask

Follow v1's fixed real-input protocol, numerical gates, same-GPU interleaved five-way comparison, twelve states, six repeats and three warmup calls per method. Original v1 code/results remain immutable; running SR jobs remain untouched. No new training, calibration, compile or custom kernels.

Difference from v1: cached KV buffers now retain Full's [B,S,H*D] contiguous layout; Action updates copy contiguous32-token slabs, with cached head views for SDPA. B_shared's identical indices across heads allow an exact 2D original-mask intersection instead of materializing24 identical masks. No original mask entries or Action KV are bypassed. Same strict real-QKV, restrictive-mask, end-action and observation-reset numerical gates must pass before timing. Report directly versus Full and original B_shared in this run; do not compare absolute times from different GPUs to claim the v1-to-v2 effect.

The goal is measured model-call latency savings. If equivalence fails, stop and retain v1 as the verified implementation. Frozen-state action equivalence and timing do not establish closed-loop SR for the optimized implementation.
