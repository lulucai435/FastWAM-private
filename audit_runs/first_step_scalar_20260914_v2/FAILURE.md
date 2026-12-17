# v2 preflight failure

- Job: `pt-srwolhga`
- State transition: `RUNNING` at 2026-09-14 14:47 Asia/Shanghai; `FAILED` at 14:51
- Hardware check: NVIDIA H100 80GB HBM3, 81,080 MiB free
- CUDA check: PyTorch 2.7.1+cu128, CUDA 12.8 available
- Frozen source verification: passed, content SHA-256 `b2bd650a795788d9a22aca18454ba8a8dcdbb35878a02c91fc2e024b49a9a504`
- The strict NFE10 replay gate passed for the first state.
- Failure: `api_pooled` had shape `(5, 1024)` while the audit summary had shape `(5,)`.

Root cause: the existing compiled feature denoiser returns per-layer token means, not full token hidden tensors. v2 incorrectly treated those means as hidden tensors and reduced the feature dimension again. No feature artifact was committed.

Resolution: v3 uses an audit-only compiled graph that mirrors the normal Action-DiT layer operations and performs mean, RMS, and token-dispersion reductions inside the graph. Only compact summaries leave the graph, no extra Action-DiT call is made, and the strict replay gate remains unchanged.
