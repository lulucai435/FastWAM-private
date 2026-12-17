# Fast-WAM Action-DiT block skipping feasibility audit

**GO for a subsequent BAC residual-error / adaptive-scheduling audit.** Compile+Graph cached residuals reduce full model-call wall latency from **95.122 ms to 71.172 ms (25.18% reduction, 1.337×)** at 75% eligible skips (203/300 total calls). At 50% eligible skips, the reduction is **20.22% (1.253×)**. These are fixed-schedule performance results, not a deployment recommendation or success-rate result.

## Allocation and measurement scope

- **a4_01e02 / pt-f8tcebyi:** four Full modes and six Eager skip methods completed. The job then failed before strong-mode skip data was produced; termination cause remains unconfirmed.
- **a5_01e02_recovery / pt-oit8718w:** SUCCEEDED; Full Eager, Full Compile+Graph and all six Compile+Graph skip methods completed. See [terminal evidence](A5_TERMINAL.json).
- Two different H100 80GB GPUs, both driver 580.95.05, PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 90701; 1 GPU / 8 CPU / 128 GiB per job. GPU UUIDs are in [runtime_config.json](runtime_config.json). **Ratios always use a Full baseline from the same allocation.** Results are not pooled across GPUs.
- Same 12 frozen RoboTwin states, prompts, observations, proprioception and initial noise; BF16, H=32, N=10, sigma shift=5, 30 blocks, output shape [32,14]. Three warmups per state, five synchronized wall repetitions (60/method), two separate coarse action repetitions (24/method). State order is shuffled in each wall repetition.
- Compile optimizes the original action denoiser with fullgraph=True/dynamic=False and triton.cudagraphs=False. Explicit CUDA Graph captures all ten action steps and scheduler updates. Video prefill, text encoder, Image VAE and original scheduler math remain unchanged. Whole-model fullgraph is not assumed. Full model wall includes CPU action return and excludes simulator, upstream camera processing and cold model loading.
- Action elapsed includes scheduler work and Graph live-input copies; it is broader than the historical denoiser-only 252.219 ms. Instrumented wall is saved separately and is never substituted for normal wall.

## Phase A: Full baselines

| Attempt | Method | Wall mean | Median | P90 | Action mean | Speedup vs Eager | Max action error |
|---|---|---:|---:|---:|---:|---:|---:|
| a4_01e02 | eager_full | 310.230 | 310.529 | 314.445 | 253.042 | 1.000× | 0 |
| a4_01e02 | compile_full | 161.088 | 160.822 | 162.539 | 105.113 | 1.926× | 0.03125 |
| a4_01e02 | graph_full | 126.779 | 125.539 | 133.241 | 69.788 | 2.447× | 0 |
| a4_01e02 | compile_graph_full | 94.436 | 93.187 | 94.960 | 37.806 | 3.285× | 0.03125 |
| a5_01e02_recovery | eager_full | 313.593 | 312.215 | 326.586 | 244.292 | 1.000× | 0 |
| a5_01e02_recovery | compile_graph_full | 95.122 | 93.304 | 98.853 | 37.730 | 3.297× | 0.03125 |

All latency values are milliseconds. **Compile+Graph is the fastest valid Full mode in the a4 four-way comparison (94.436 ms, 3.285× Eager)** and revalidates at 95.122 ms in a5. Full Eager reproduces historical 305.457 ms at 310.230 ms (+1.56%) and 313.593 ms (+2.66%). The allocation/reservation and driver environment differ from the historical job; this modest drift is disclosed rather than using the historical timing as a speedup denominator. The a5 Eager coarse instrumented wall is 299.299 ms versus normal wall 313.593 ms, showing run-to-run / instrumentation variation; these separate passes are not an additive decomposition.

## Phase B: whole-block skipping

The first step executes every block. The 270 remaining eligible calls use fixed, distributed layer×step masks from [skip_schedule.json](skip_schedule.json). Bypass and cached use identical masks; no scheduler step is removed. Bypass skips all block tensor work. Cached stores `output-input` after each executed block and adds its latest residual when skipped; cache is reset per model call.

| Eligible target | Actual eligible | Actual total | Full calls | Cached reads | Cached updates |
|---:|---:|---:|---:|---:|---:|
| 0% | 0/270 | 0/300 (0%) | 300 | 0 | 0 (Full) |
| 25% | 68/270 | 68/300 (22.67%) | 232 | 68 | 232 |
| 50% | 135/270 | 135/300 (45.00%) | 165 | 135 | 165 |
| 75% | 203/270 | 203/300 (67.67%) | 97 | 203 | 97 |

### eager — a4_01e02

| Method | Wall mean | Median | P90 | Action mean | Action median | Action P90 | Wall speedup vs same-mode Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| eager_full | 310.230 | 310.529 | 314.445 | 253.042 | 253.033 | 255.739 | 1.000× |
| eager_bypass_25 | 249.223 | 248.445 | 251.904 | 192.854 | 192.830 | 194.459 | 1.245× |
| eager_cached_25 | 257.168 | 257.095 | 261.096 | 199.574 | 197.945 | 207.928 | 1.206× |
| eager_bypass_50 | 199.004 | 199.352 | 201.206 | 143.324 | 143.088 | 144.765 | 1.559× |
| eager_cached_50 | 202.910 | 202.558 | 204.288 | 145.524 | 145.144 | 146.475 | 1.529× |
| eager_bypass_75 | 142.952 | 142.546 | 144.256 | 85.615 | 85.501 | 86.400 | 2.170× |
| eager_cached_75 | 147.784 | 147.192 | 152.851 | 89.397 | 88.998 | 91.628 | 2.099× |

### compile_graph — a5_01e02_recovery

| Method | Wall mean | Median | P90 | Action mean | Action median | Action P90 | Wall speedup vs same-mode Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| compile_graph_full | 95.122 | 93.304 | 98.853 | 37.730 | 37.722 | 37.762 | 1.000× |
| compile_graph_bypass_25 | 84.412 | 83.819 | 86.403 | 29.442 | 29.436 | 29.478 | 1.127× |
| compile_graph_cached_25 | 84.805 | 84.263 | 86.217 | 29.453 | 29.452 | 29.467 | 1.122× |
| compile_graph_bypass_50 | 76.842 | 76.467 | 78.036 | 21.226 | 21.223 | 21.236 | 1.238× |
| compile_graph_cached_50 | 75.892 | 75.572 | 77.058 | 21.284 | 21.278 | 21.319 | 1.253× |
| compile_graph_bypass_75 | 68.688 | 68.336 | 71.195 | 12.899 | 12.900 | 12.907 | 1.385× |
| compile_graph_cached_75 | 71.172 | 71.083 | 71.511 | 12.925 | 12.917 | 12.961 | 1.337× |

![Full model wall latency](wall_latency.png)

![Action elapsed](action_latency.png)

## Phase C: interpretation and limits

**At 50% eligible skipping (45% of total calls):** Eager cached reduces Action elapsed 253.042 → 145.524 ms (1.739×), and full wall 310.230 → 202.910 ms (1.529×, 34.59% reduction). Compile+Graph cached reduces Action elapsed 37.730 → 21.284 ms (1.773×), and full wall 95.122 → 75.892 ms (1.253×, 20.22% reduction). Thus both execution modes benefit, but the whole-model gain is smaller after execution optimization.

**Cache overhead:** the following are measured cached-minus-bypass differences at equal masks, not isolated kernel costs. Methods run sequentially in separate processes. The negative full-wall delta at 50% does not establish that caching is faster than bypass.

| Mode | Eligible target | Cached − bypass wall (ms) | Cached − bypass Action (ms) |
|---|---:|---:|---:|
| eager | 25% | +7.945 | +6.720 |
| eager | 50% | +3.906 | +2.200 |
| eager | 75% | +4.832 | +3.782 |
| compile_graph | 25% | +0.393 | +0.012 |
| compile_graph | 50% | -0.950 | +0.058 |
| compile_graph | 75% | +2.484 | +0.026 |

At 50%, Eager cached retains 96.5% of the wall reduction seen with bypass. In Compile+Graph the Action differences are only 0.012–0.058 ms across the three schedules, while whole-wall differences range from −0.950 to +2.484 ms. This supports low measured cache-path overhead in this static compiled/captured workload; it does not isolate memory traffic, fusion, host scheduling or measurement drift.

**Variability:** [paired_differences.csv](paired_differences.csv) gives same-state mean differences and their observed range across the 12 states. These are descriptive ranges, not confidence intervals over independent deployments or allocations. Five repeats/state and one allocation per skip mode do not establish general hardware variability.

- Compile+Graph cached 25%: Full-minus-cached state-mean wall range 6.095–14.300 ms; positive for 12/12 states.
- Compile+Graph cached 50%: Full-minus-cached state-mean wall range 16.955–24.202 ms; positive for 12/12 states.
- Compile+Graph cached 75%: Full-minus-cached state-mean wall range 21.717–28.993 ms; positive for 12/12 states.

**Bottlenecks:** the large Eager→Compile/Graph improvements establish execution-mode sensitivity; they do not uniquely attribute time to launch overhead or host scheduling. There is no new profiler/timeline evidence here to separate GPU compute, launch gaps and memory operations. No subtraction of the historical 73.4 ms kernel sum from wall/coarse elapsed is used. Upstream components stay unchanged, so reducing only the action loop has a diminishing whole-model return.

**Compared with Video-KV pruning:** previous cached60/cached30 took 313.188/315.549 ms versus 305.457 ms Full and did not accelerate inference. Whole-block residual reuse gives a measured 20–25% further wall reduction on top of Compile+Graph. It is a more promising performance target under this fixed workload, although the historical absolute times are from another allocation.

**Decision:** the ≥10% wall-reduction screening threshold was recorded before these results. The 50% and 75% cached cases exceed it against the same-allocation strong Full baseline. **GO for residual-error analysis, then ACS/BUA and closed-loop SR validation as separate future work.** The 25% case is just above the threshold (10.85%) and is not the sole basis for the decision. Static schedule specialization is a latency ceiling: adaptive decisions and new schedule compilation could add overhead. This audit neither implements full BAC nor claims preserved closed-loop success.

## Numerical validation

All actions are finite with shape [32,14]. Graph Full equals Eager exactly; compiled Full max absolute error is 0.03125 and max per-state RMSE is 0.00620449, below the provisional max_abs≤0.25 / RMSE≤0.02 gate. This gate is for numerical baseline eligibility, not task quality. Each optimized mode is compared to the same-allocation Full Eager on identical frozen inputs. Saved action arrays were independently checked against the numerical CSV during finalization.

| Attempt | Method | Max abs | Mean abs | Mean state RMSE | Max state RMSE |
|---|---|---:|---:|---:|---:|
| a4_01e02 | eager_full | 0 | 0 | 0 | 0 |
| a4_01e02 | compile_full | 0.03125 | 0.00206408 | 0.00368979 | 0.00620449 |
| a4_01e02 | graph_full | 0 | 0 | 0 | 0 |
| a4_01e02 | compile_graph_full | 0.03125 | 0.00206408 | 0.00368979 | 0.00620449 |
| a4_01e02 | eager_bypass_25 | 1.21875 | 0.165188 | 0.213085 | 0.453119 |
| a4_01e02 | eager_cached_25 | 0.1875 | 0.026864 | 0.0358854 | 0.0719614 |
| a4_01e02 | eager_bypass_50 | 3.82031 | 0.432612 | 0.563544 | 1.52961 |
| a4_01e02 | eager_cached_50 | 0.84375 | 0.0824146 | 0.111157 | 0.292666 |
| a4_01e02 | eager_bypass_75 | 4.77344 | 0.616738 | 0.792884 | 1.86743 |
| a4_01e02 | eager_cached_75 | 0.78125 | 0.0993385 | 0.128759 | 0.278078 |
| a5_01e02_recovery | eager_full | 0 | 0 | 0 | 0 |
| a5_01e02_recovery | compile_graph_full | 0.03125 | 0.00206408 | 0.00368979 | 0.00620449 |
| a5_01e02_recovery | compile_graph_bypass_25 | 1.21875 | 0.165073 | 0.212968 | 0.453017 |
| a5_01e02_recovery | compile_graph_cached_25 | 0.1875 | 0.0264978 | 0.0354558 | 0.0716526 |
| a5_01e02_recovery | compile_graph_bypass_50 | 3.82031 | 0.432585 | 0.563511 | 1.52952 |
| a5_01e02_recovery | compile_graph_cached_50 | 0.84375 | 0.0820056 | 0.110627 | 0.291461 |
| a5_01e02_recovery | compile_graph_bypass_75 | 4.77344 | 0.616776 | 0.792899 | 1.86755 |
| a5_01e02_recovery | compile_graph_cached_75 | 0.78125 | 0.0987535 | 0.128033 | 0.276826 |

Cached outputs have substantially less deviation than bypass but are not equivalent to Full. High-skip cached error is material and is not monotonic with skip fraction. No schedule was selected by error or searched for quality. Per-state results are in [numerical_checks.csv](numerical_checks.csv).

Original-versus-adapted Eager is exact for all 12 states; zero-skip bypass/cached agree exactly on the tested real state. Graph copies every live tensor before replay; changed-noise and changed-observation probes pass against eager execution of the same variant. Every timed output also equals its own warmup reference, including after other states, checking cross-call cache isolation.

## Setup, compiler diagnostics and memory

All methods completed without recorded Dynamo graph breaks; compiler counters are unchanged across steady-state timing. Full compilation uses one graph, each compiled skip schedule uses ten specialized graphs. New CUDA Graph signatures during timing are rejected. No warmup/compile/capture cost enters the latency tables.

**The capture-setup timer includes static buffer cloning, stream warmup (including compilation), synchronization and capture. It is not pure CUDA capture time.** Dynamo compile-inner time overlaps setup and capture-setup; these columns must not be added. Disk compiler cache is shared within an attempt, so setup durations are not controlled cold-compile comparisons. Full detailed compiler metrics and setup/steady memory peaks are in runtime_config.json.

| Attempt | Method | Setup/warmup s | Dynamo compile-inner s | Capture-setup s | Setup peak allocated GiB | Steady peak allocated GiB | Steady reserved GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| a4_01e02 | eager_full | 17.350 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | compile_full | 114.105 | 106.361 | 0.000 | 23.316 | 23.316 | 23.602 |
| a4_01e02 | graph_full | 7.801 | 0.000 | 1.426 | 23.391 | 23.391 | 23.709 |
| a4_01e02 | compile_graph_full | 36.434 | 30.608 | 31.544 | 23.391 | 23.391 | 23.693 |
| a4_01e02 | eager_bypass_25 | 10.639 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | eager_cached_25 | 10.682 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | eager_bypass_50 | 8.901 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | eager_cached_50 | 8.805 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | eager_bypass_75 | 6.687 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a4_01e02 | eager_cached_75 | 6.783 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a5_01e02_recovery | eager_full | 17.138 | 0.000 | 0.000 | 23.317 | 23.317 | 23.592 |
| a5_01e02_recovery | compile_graph_full | 96.839 | 90.712 | 92.017 | 23.391 | 23.391 | 23.693 |
| a5_01e02_recovery | compile_graph_bypass_25 | 195.415 | 188.615 | 190.655 | 23.391 | 23.391 | 23.693 |
| a5_01e02_recovery | compile_graph_cached_25 | 336.619 | 328.126 | 332.058 | 23.391 | 23.391 | 23.697 |
| a5_01e02_recovery | compile_graph_bypass_50 | 119.724 | 114.144 | 115.402 | 23.391 | 23.391 | 23.693 |
| a5_01e02_recovery | compile_graph_cached_50 | 239.765 | 232.726 | 235.510 | 23.391 | 23.391 | 23.695 |
| a5_01e02_recovery | compile_graph_bypass_75 | 73.212 | 67.743 | 68.936 | 23.391 | 23.391 | 23.693 |
| a5_01e02_recovery | compile_graph_cached_75 | 235.495 | 229.361 | 231.395 | 23.391 | 23.391 | 23.695 |

## Code audit, failures and reproducibility

See [CODE_AUDIT.md](CODE_AUDIT.md) for model structure, full forward path, prefill boundaries, existing compile support, dynamic-shape risks and cache state analysis. The source/config snapshot has 82 hashed files, from inference_breakdown_20261015_v1/source; parent HEAD is recorded, but snapshot hashes identify the actual code. No production source, checkpoint, H/N, learned modules, prior Video-KV or SR outputs are changed. Experimental benchmark entry points require `--enable-block-skipping-audit`.

a1 failed before measurements because system cuDNN 9.3 components mixed with bundled 9.7.1. The worker now prioritizes bundled cuDNN while keeping host libcuda ahead of CUDA compatibility libraries; preflight checks CUDA and cuDNN 90701. a2 was replaced while pending, a3 is suspended, and a4 failed after its ten measured groups. These failures are not evidence of compile/graph incompatibility. a5 completed the missing six groups; no required measurement remains missing.

To reproduce all 16 distinct configurations on an allocated H100 worker with the recorded image, two AFS mounts and assets, choose a **new attempt name**:

```bash
timeout --signal=TERM --kill-after=60s 10800 bash \
  /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/worker.sh repro_full_01
```

The worker sets driver/cuDNN paths, verifies manifests, runs semantic tests, then invokes `run_audit.py --enable-block-skipping-audit --attempt repro_full_01`. Use `worker_recovery.sh repro_strong_01` for the two-baseline/six-skip recovery scope. Existing attempt directories are rejected. `submit_a5_01e02_recovery.sh` and `submission_plan_a5_01e02_recovery.json` preserve the exact executed resource configuration; submitting another billable job requires authorization.

To regenerate this combined analysis from the preserved completed attempts (CPU only):

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/fastwam-audit-mpl \
  /data/code/FastWAM/.venv/bin/python \
  /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/finalize.py
```

## Deliverables and coverage

- [latency_results.csv](latency_results.csv): 1,080 wall samples, keyed by attempt/method/state/repeat.
- [summary.csv](summary.csv): 18 measured groups (16 distinct configurations plus two recovery Full repeats).
- [action_latency_results.csv](action_latency_results.csv): 432 coarse samples; instrumented wall retained.
- [numerical_checks.csv](numerical_checks.csv), per-method `actions.npz`: paired output checks and fresh replay probes.
- [skip_schedule.json](skip_schedule.json): all full layer×step masks; read/update counts in summary.
- [runtime_config.json](runtime_config.json): full hardware/model/compiler/source metadata by allocation/method.
- PNG/SVG wall and Action plots, [paired_differences.csv](paired_differences.csv), [FINAL_VERIFICATION.json](FINAL_VERIFICATION.json), [COMPLETION_AUDIT.md](COMPLETION_AUDIT.md).
- `runtime.py`, `benchmark.py`, `run_audit.py`, `worker.sh`, recovery scripts and `finalize.py`: reproducible code.

Existing per-attempt data and reports remain intact. The root report supersedes the earlier preparation status retained in PREPARATION_REPORT.md. No training, adaptive BAC implementation or closed-loop rollout is part of this completed feasibility audit.
