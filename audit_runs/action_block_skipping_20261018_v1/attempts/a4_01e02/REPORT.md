# Action-DiT block skipping latency audit — partial results

**Incomplete: job `pt-f8tcebyi` failed at18:41 after10 completed methods (600 wall samples). All6 Compile+Graph skipping configurations remain unmeasured. The first of those methods was started but produced no timing or traceback. Root cause is unconfirmed; platform live logs have expired. No BAC GO/NO-GO conclusion is established.**

Strongest numerically valid Full: **compile_graph_full**, 94.436 ms model wall; 3.285× versus measured Eager.

H100, BF16, H=32, N=10, sigma shift=5; 30 blocks. Same 12 frozen RoboTwin states as the previous audit. Each method has three warmups per state and five synchronized measurements per state. Action elapsed is measured separately in two coarse repetitions per state. Compilation and capture are excluded from timing.

Optimization scope: the ten-step action loop. Video prefill, text encoder and Image VAE remain eager. Action-loop timing includes scheduler updates; Graph also includes current-input copies. This scope is slightly broader than the previous denoiser-only 252.219 ms. Model wall covers the full original model-call boundary and CPU action return.

| Method | Wall mean | Median | P90 | Action elapsed | vs Eager | vs strong | Max action error |
|---|---:|---:|---:|---:|---:|---:|---:|
| eager_full | 310.230 | 310.529 | 314.445 | 253.042 | 1.000× | 0.304× | 0 |
| compile_full | 161.088 | 160.822 | 162.539 | 105.113 | 1.926× | 0.586× | 0.03125 |
| graph_full | 126.779 | 125.539 | 133.241 | 69.788 | 2.447× | 0.745× | 0 |
| compile_graph_full | 94.436 | 93.187 | 94.960 | 37.806 | 3.285× | 1.000× | 0.03125 |
| eager_bypass_25 | 249.223 | 248.445 | 251.904 | 192.854 | 1.245× | 0.379× | 1.21875 |
| eager_cached_25 | 257.168 | 257.095 | 261.096 | 199.574 | 1.206× | 0.367× | 0.1875 |
| eager_bypass_50 | 199.004 | 199.352 | 201.206 | 143.324 | 1.559× | 0.475× | 3.82031 |
| eager_cached_50 | 202.910 | 202.558 | 204.288 | 145.524 | 1.529× | 0.465× | 0.84375 |
| eager_bypass_75 | 142.952 | 142.546 | 144.256 | 85.615 | 2.170× | 0.661× | 4.77344 |
| eager_cached_75 | 147.784 | 147.192 | 152.851 | 89.397 | 2.099× | 0.639× | 0.78125 |

All latency values are milliseconds. Bypass/cached errors describe numerical change, not deployment quality.

| Method | Eligible skip | Skipped / 300 | Full calls | Cache reads | Cache updates |
|---|---:|---:|---:|---:|---:|
| eager_full | 0.000% | 0 | 300 | 0 | 0 |
| compile_full | 0.000% | 0 | 300 | 0 | 0 |
| graph_full | 0.000% | 0 | 300 | 0 | 0 |
| compile_graph_full | 0.000% | 0 | 300 | 0 | 0 |
| eager_bypass_25 | 25.185% | 68 | 232 | 0 | 0 |
| eager_cached_25 | 25.185% | 68 | 232 | 68 | 232 |
| eager_bypass_50 | 50.000% | 135 | 165 | 0 | 0 |
| eager_cached_50 | 50.000% | 135 | 165 | 135 | 165 |
| eager_bypass_75 | 75.185% | 203 | 97 | 0 | 0 |
| eager_cached_75 | 75.185% | 203 | 97 | 203 | 97 |

![Wall latency](wall_latency.png)

![Action latency](action_latency.png)

Eager reproduction: 310.230 ms versus historical 305.457 ms (+1.56%). Different allocations and software/driver details must be considered; GPU UUID and full configuration are recorded per method.

At 50% eligible skips (135/300 = 45% total), eager: bypass saves 111.226 ms model wall; cached saves 107.320 ms. Cached Action-DiT speedup is 1.739×, full model speedup 1.529×. Residual caching costs +3.906 ms relative to bypass.

**Recommendation unresolved:** strong-mode cached measurements are incomplete; Eager-only gains do not establish a GO.

Historical Video-KV pruning achieved 313.188/315.549 ms versus 305.457 ms Full (no speedup). Whole-block removal must be assessed against the current strong Full values above, not those historical absolute times. No new profiler/timeline attribution is inferred here: kernel sums cannot be subtracted from wall time to identify CPU overhead. Graph/Eager differences are empirical evidence of execution-mode sensitivity, not a unique bottleneck diagnosis.

Numerical acceptance for optimized Full requires matching shape, finite outputs, per-state max absolute error ≤0.25 and RMSE ≤0.02 in normalized actions. These are explicit provisional numerical gates, not a closed-loop SR guarantee. numerical_checks.csv preserves actual errors, including changed-noise and changed-observation replay checks. Cached residual is initialized by all 30 blocks on step one and discarded after each chunk; cache subtraction/addition is timed.

Setup/warmup and capture duration, peak allocated/reserved memory, Dynamo counters and compile options are in runtime_config.json. Fullgraph compilation errors are preserved in individual FAILURE.json/logs; graph breaks during successful compiled calls are disallowed. No runtime compile or capture is accepted in steady-state measurements.

