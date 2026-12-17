# v1 preflight failure

- Job: `pt-7dklzdw5`
- State transition: `RUNNING` at 2026-09-14 08:28 Asia/Shanghai; `FAILED` at 08:32
- Hardware check: NVIDIA H100 80GB HBM3, 81,080 MiB free
- CUDA check: PyTorch 2.7.1+cu128, CUDA 12.8 available
- Frozen source verification: passed, content SHA-256 `fa7fc76369432ca6b72dd52f3d90f926f61e05ad0b512aa9073e4eb9b60ec0b4`
- Failure: first preflight state's NFE10 replay RMSE was `0.0017527409`, above the predeclared `0.001` gate
- State: `libero_10_task00_episode000_chunk0000`

Root cause: v1 replaced the normally compiled first feature denoiser with an eager wrapper in order to intercept post-block tensors. The prior reference replay used the compiled feature denoiser and had RMSE `0.0` for this state. The eager/compiled execution-path mismatch therefore invalidated v1 before any feature artifact was committed. The gate was not relaxed.

Resolution: v2 delegates the same existing first call to an identically configured compiled feature denoiser, then immediately summarizes its already-returned hidden tensors. It adds no Action-DiT call, retains no hidden tokens, and uses an independent output directory.
