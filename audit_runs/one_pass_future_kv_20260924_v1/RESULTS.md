# One-pass future-KV audit

**Audit completed; numerical acceptance FAIL in compiled mode.** Eager BF16
passed with exactly identical current K/V and final actions. Do not treat the
compiled joint path as an invariant replacement for the baseline.

Job `pt-gqpwf843` finished all comparisons and tensor exports, then deliberately
raised the final acceptance error. Its platform state is `FAILED`; this is not
an incomplete run or evidence of SPOT reclamation. Hardware: NVIDIA H100 80GB
HBM3, PyTorch 2.7.1+cu128, CUDA 12.8.

## Setting and implementation

Four frozen states, one per LIBERO suite (task 0 / episode 0 / planning index 0),
H32, N10, sigma shift 5, action seed 42; future-noise seeds 71 and 72. Baseline
and joint candidates reuse the same observation, conditioning, proprioception,
and initial action noise, and are compared **within the same execution mode**.
No environment steps, rollout, classifier, Dynamic-N changes, or H64 training.

Changed files:

- `src/fastwam/models/wan22/fastwam.py`: optional `future_video_noise`, default off;
  one joint prefill, current/future cache split, separate future-KV export.
- `experiments/libero/audit_one_pass_future_kv.py`: GPU comparisons, traces,
  matched timing, serialization and report.
- `tests/test_one_pass_future_kv.py`: CPU regression and deliberately leaking
  mask negative control; 19 tests passed together with the existing probe tests.
- This audit directory: frozen source, protocol, launcher, collection verifier,
  and reports. Historical snapshots were not modified.

## Shapes and temporal indexing

| Quantity | Layout |
|---|---|
| Joint latent `[current, epsilon1, epsilon2]` | `[1,48,3,14,28]` |
| Current / future1 / future2 token intervals | `[0,98)` / `[98,196)` / `[196,294)` |
| Per-slot K and V, each of 30 layers | `[1,98,3072]` |
| Native temporal positions | 0 / 1 / 2 |
| Current / future1 / future2 timestep | 0 / 1000 / 1000 |
| Future1 action offsets | +4,+8,+12,+16 |
| Future2 action offsets | +20,+24,+28,+32 |

The existing `first_frame_causal` mask blocks current→future attention; future
slots may attend current **and each other**. Runtime traces verify one 294-token
prefill and ten Action-DiT calls, each receiving only 98 current keys/values
per layer and a `[32,130]` action attention mask. Future keys are physically
excluded, not merely masked inside Action-DiT.

Future K/V is a single-forward representation of sigma=1 noisy inputs, **not**
a denoised future observation or a validated verifier signal.

## Invariance results

Predeclared limits: each layer's K and V relative L2 ≤0.01, cosine ≥0.9999;
final normalized action chunk RMSE ≤0.001. Thresholds were not relaxed.

Eager: all four states and both seeds have current-KV relative L2, max/mean
absolute difference and action RMSE **exactly zero**. Cosine is mathematically
1 for these identical tensors; the worker's float32 cosine reduction contains
small rounding error. Independent float64 metrics are also supplied.

| Suite | Compiled worst layer K/V relative L2 | KV PASS | Action RMSE | Action PASS |
|---|---:|---|---:|---|
| LIBERO-Long (`libero_10`) | 0.01001452 | No | 0.00207478 | No |
| LIBERO-Goal | 0.01000179 | No | 0.00164577 | No |
| LIBERO-Object | 0.00920658 | Yes | 0.00182634 | No |
| LIBERO-Spatial | 0.00994685 | Yes | 0.00215977 | No |

Table values were independently recomputed from seed-71 tensors in float64.
Seed 72 has the same worker-reported error metrics and acceptance outcomes.
Minimum independently recomputed compiled cosine is 0.99994986, so the cosine
criterion passes; the two KV failures are relative-L2 failures. All structural,
conditioning, action-noise, default-export, serialization, and timing checks pass.

The eager exact match, correct mask, identical first-layer current K/V even in
compiled mode, and seed-independent reported errors are consistent with
shape-dependent compiled BF16 numerical effects. This is an **inference**, not
a proven attribution to a particular kernel; no further GPU diagnosis was run.
The audit does not establish a closed-loop success-rate effect.

## Matched Video-DiT timing

| Execution mode | Current-only C_A | Joint C_C | C_C/C_A |
|---|---:|---:|---:|
| Eager BF16 | 27.693 ms | 27.467 ms | 0.992× |
| Compiled BF16 | 7.135 ms | 9.716 ms | 1.362× |

Arithmetic means over 120 samples per path/mode (30 alternating-order pairs
per state, following five warmup pairs). CUDA is synchronized around each
measurement; compilation count does not increase inside measured windows.
The compiled extra cost is **2.581 ms (+36.2%)** per prefill on this worker.

These measurements cover the prepared Video-DiT transformer prefill core only:
no output head, VAE/text encoding, prepare, cache copying/export, or Action-DiT.
They are not end-to-end planning latency. The small eager difference does not
establish a speedup for joint processing.

## Saved artifacts and verification

Both future slots' full all-layer K/V are saved for seed 71 in all eight
state/mode `.pt` files (about 142 MiB each), alongside current K/V, actions and
noise. Exact serialization round trips passed. Collection independently verified
all eight file hashes, shapes, finite future values, input noise, and 480
layer/K-or-V comparisons against saved baseline/current tensors. Seed 72 has
worker metrics and traces, but no separate full tensor dump.

- [Per-layer float64 metrics, seed 71](PER_LAYER_SEED71.csv): relative L2,
  cosine, max/mean absolute difference, and RMSE for every state/mode/layer/K-or-V.
- [Collection verification and tensor paths/hashes](COLLECTION_VERIFIED.json).
- [Worker metrics and traces, both seeds](/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1/RUN_RESULT.json).
- [Original worker report](/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1/RESULTS.md).
- [Frozen protocol](PROTOCOL.md), [submission authorization](AUTHORIZATION.md).

The cluster-operations workflow was used to pin source/input provenance,
verify the authorized pool and both mounts, and collect the failed acceptance
result without modifying thresholds or automatically resubmitting.
