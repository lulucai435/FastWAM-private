# One-pass future-KV audit — implementation status

GPU audit **completed; compiled numerical acceptance FAIL**. Job `pt-gqpwf843`
finished all comparisons, timing and exports, then exited with the final
acceptance error. See [final results](RESULTS.md) and
[independent collection verification](COLLECTION_VERIFIED.json).

## Implemented

`FastWAM.infer_action(future_video_noise=...)` now supports an opt-in joint
current + two future-noise-slot prefill. Omitting this argument keeps the
current-only path. No scheduler, Dynamic-N, model weight, or training changes.

The first-frame-causal mask prevents current queries from attending future
noise. Both future slots can attend each other and the current slot. The joint
cache is split before action inference: Action-DiT receives only current K/V.
Full future K/V is returned separately and can be serialized for later use.

| Item | Released-model expected layout |
|---|---|
| Joint latent | `[1,48,3,14,28]` |
| Token indices | current `[0,98)`, future1 `[98,196)`, future2 `[196,294)` |
| K/V per slot, per layer | `[1,98,3072]`, 30 layers |
| Video timestep | current 0; future1/2 1000, sigma=1 |
| Native temporal position | 0 / 1 / 2 |
| Action attention mask | `[32,130]`, only 98 video keys + 32 action keys |
| Future1 temporal coverage | +4,+8,+12,+16 actions |
| Future2 temporal coverage | +20,+24,+28,+32 actions |

Future K/V is the representation of noisy sigma=1 inputs after a single
transformer pass, **not** a denoised future observation. No video output head
is required for KV construction.

## Verification status

| Check | Result |
|---|---|
| CPU real tiny DiT/MoT/Action-DiT regression suite | 19 tests passed |
| Single joint prefill / current-only Action-DiT inputs | PASS on CPU |
| Current KV/action invariance under future-noise perturbations | PASS on CPU |
| Negative control: intentionally leaking attention mask | Contamination detected |
| Future KV serialization / storage lifetime | PASS on CPU |
| Frozen source/input and original `/share` provenance | PASS |
| Released checkpoint BF16 invariance | Eager PASS (exact); compiled FAIL |
| Compiled C_A, C_C and C_C/C_A | 7.135 ms, 9.716 ms, 1.362x |

Tests: `cpu_tests.xml`. Frozen snapshot: `source_v1`, 174 files,
content SHA256 `ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
The test run has five existing pytest JUnit `record_property` format warnings,
not test failures.

The GPU harness saves per-layer relative L2, cosine, max/mean absolute
differences, action RMSE, call traces, full future KV tensors with hashes,
and a final `RESULTS.md`. See [PROTOCOL.md](PROTOCOL.md) for fixed thresholds,
matched timing definition and the bounded resource request.

The user authorized one submission. Job `pt-gqpwf843` was created on
2026-09-24 at 19:36:09 +08:00. Resolved configuration was checked: one SPOT
GPU on `computing-cluster-01e`, both exact AFS mounts, NORMAL priority,
zero platform retries, and the one-hour bounded launcher. The runtime verified
NVIDIA H100 80GB HBM3. All four states and both modes completed; the job's
terminal state is FAILED because compiled invariance did not meet the fixed
thresholds. No retry was submitted. This is an audit result, not a claim that
the compiled joint path is an accepted replacement for the baseline.
