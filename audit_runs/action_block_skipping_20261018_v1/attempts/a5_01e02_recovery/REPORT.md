> Recovery scope: two Full baselines and six Compile+Graph skip methods. Four-mode baseline selection and Eager skip measurements are in a4_01e02. All speedup ratios in this report use this recovery allocation only.

# Action-DiT block skipping latency audit

Strongest numerically valid Full: **compile_graph_full**, 95.122 ms model wall; 3.297× versus measured Eager.

H100, BF16, H=32, N=10, sigma shift=5; 30 blocks. Same 12 frozen RoboTwin states as the previous audit. Each method has three warmups per state and five synchronized measurements per state. Action elapsed is measured separately in two coarse repetitions per state. Compilation and capture are excluded from timing.

Optimization scope: the ten-step action loop. Video prefill, text encoder and Image VAE remain eager. Action-loop timing includes scheduler updates; Graph also includes current-input copies. This scope is slightly broader than the previous denoiser-only 252.219 ms. Model wall covers the full original model-call boundary and CPU action return.

| Method | Wall mean | Median | P90 | Action elapsed | vs Eager | vs strong | Max action error |
|---|---:|---:|---:|---:|---:|---:|---:|
| eager_full | 313.593 | 312.215 | 326.586 | 244.292 | 1.000× | 0.303× | 0 |
| compile_graph_full | 95.122 | 93.304 | 98.853 | 37.730 | 3.297× | 1.000× | 0.03125 |
| compile_graph_bypass_25 | 84.412 | 83.819 | 86.403 | 29.442 | 3.715× | 1.127× | 1.21875 |
| compile_graph_cached_25 | 84.805 | 84.263 | 86.217 | 29.453 | 3.698× | 1.122× | 0.1875 |
| compile_graph_bypass_50 | 76.842 | 76.467 | 78.036 | 21.226 | 4.081× | 1.238× | 3.82031 |
| compile_graph_cached_50 | 75.892 | 75.572 | 77.058 | 21.284 | 4.132× | 1.253× | 0.84375 |
| compile_graph_bypass_75 | 68.688 | 68.336 | 71.195 | 12.899 | 4.565× | 1.385× | 4.77344 |
| compile_graph_cached_75 | 71.172 | 71.083 | 71.511 | 12.925 | 4.406× | 1.337× | 0.78125 |

All latency values are milliseconds. Bypass/cached errors describe numerical change, not deployment quality.

| Method | Eligible skip | Skipped / 300 | Full calls | Cache reads | Cache updates |
|---|---:|---:|---:|---:|---:|
| eager_full | 0.000% | 0 | 300 | 0 | 0 |
| compile_graph_full | 0.000% | 0 | 300 | 0 | 0 |
| compile_graph_bypass_25 | 25.185% | 68 | 232 | 0 | 0 |
| compile_graph_cached_25 | 25.185% | 68 | 232 | 68 | 232 |
| compile_graph_bypass_50 | 50.000% | 135 | 165 | 0 | 0 |
| compile_graph_cached_50 | 50.000% | 135 | 165 | 135 | 165 |
| compile_graph_bypass_75 | 75.185% | 203 | 97 | 0 | 0 |
| compile_graph_cached_75 | 75.185% | 203 | 97 | 203 | 97 |

![Wall latency](wall_latency.png)

![Action latency](action_latency.png)

Eager reproduction: 313.593 ms versus historical 305.457 ms (+2.66%). Different allocations and software/driver details must be considered; GPU UUID and full configuration are recorded per method.

At 50% eligible skips (135/300 = 45% total), compile_graph: bypass saves 18.281 ms model wall; cached saves 19.230 ms. Cached Action-DiT speedup is 1.773×, full model speedup 1.253×. Residual caching costs -0.950 ms relative to bypass.

**GO under a prespecified 10% wall-reduction screening criterion:** best strong-mode cached path compile_graph_cached_75 saves 25.18% versus strong Full. Next: residual-error audit, ACS/BUA and closed-loop SR validation.

Historical Video-KV pruning achieved 313.188/315.549 ms versus 305.457 ms Full (no speedup). Whole-block removal must be assessed against the current strong Full values above, not those historical absolute times. No new profiler/timeline attribution is inferred here: kernel sums cannot be subtracted from wall time to identify CPU overhead. Graph/Eager differences are empirical evidence of execution-mode sensitivity, not a unique bottleneck diagnosis.

Numerical acceptance for optimized Full requires matching shape, finite outputs, per-state max absolute error ≤0.25 and RMSE ≤0.02 in normalized actions. These are explicit provisional numerical gates, not a closed-loop SR guarantee. numerical_checks.csv preserves actual errors, including changed-noise and changed-observation replay checks. Cached residual is initialized by all 30 blocks on step one and discarded after each chunk; cache subtraction/addition is timed.

Setup/warmup and capture duration, peak allocated/reserved memory, Dynamo counters and compile options are in runtime_config.json. Fullgraph compilation errors are preserved in individual FAILURE.json/logs; graph breaks during successful compiled calls are disallowed. No runtime compile or capture is accepted in steady-state measurements.

