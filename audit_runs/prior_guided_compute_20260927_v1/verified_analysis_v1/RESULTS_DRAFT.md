# Prior-guided compute sweep

Single-scalar compute allocation: PENDING SCIENTIFIC REVIEW (not a verdict).

## Prior injection and execution

H32 / E16; old normalized full-policy tail p=previous[16:32]. For each N=1,...,10, u=N/10 and x[:16]=(1-u)*p+u*epsilon[:16], while x[16:32]=epsilon[16:32]. A position mask preserves the unscaled noise in the unpaired half. Each candidate is an independent N-call refinement; N10 is the fresh same-sweep reference.

Independent 5-shift schedules start at actual sigma=N/10 and end at zero. Float32 initialization is cast to BF16 before denoising. Runtime timesteps/deltas are saved separately from ideal sigma nodes. Original current-only video prefill; the fixed future-real signal is reused. 42,460 observed measured Action-DiT calls plus 30 metadata-counted warmup evaluations.

States: 772; tasks: 28. Fixed l19/V/relative-L2, mean of four scalar distances (seeds71–74), unchanged score sign. No classifier, adaptive policy, environment rerun or feature search.

Error is normalized seven-dimensional RMSE(A_N[:16], A_10[:16]). N* is the earliest N whose entire suffix remains strictly below delta, not the first threshold crossing.

## Oracle and signal association

| Delta | Mean N* | Median N* | Ideal Action-DiT reduction | Pooled rho | Task-demeaned rho | Positive / negative / zero / undefined tasks |
|---|---:|---:|---:|---:|---:|---|
| 0.01 | 6.143782 | 6.000000 | 0.385622 | 0.480719 | 0.430073 | 26 / 2 / 0 / 0 |
| 0.005 | 8.953368 | 9.000000 | 0.104663 | 0.465238 | 0.396557 | 25 / 3 / 0 / 0 |
| 0.02 | 3.866580 | 3.000000 | 0.613342 | 0.480452 | 0.471697 | 25 / 3 / 0 / 0 |
| 0.04 | 2.489637 | 1.000000 | 0.751036 | 0.495889 | 0.462752 | 26 / 2 / 0 / 0 |

Reduction is a fraction relative to 10 Action-DiT calls. It excludes the signal, prefill and other overhead; the oracle collection itself costs 55 calls per state and is not a speedup.

| Delta | Counts at N*=1,2,3,4,5,6,7,8,9,10 |
|---|---|
| 0.01 | 0, 5, 49, 115, 138, 152, 125, 90, 51, 47 |
| 0.005 | 0, 0, 0, 0, 2, 13, 29, 150, 359, 219 |
| 0.02 | 116, 87, 213, 120, 70, 69, 29, 26, 19, 23 |
| 0.04 | 480, 37, 42, 55, 65, 33, 19, 13, 18, 10 |

## N=1..10 error curves

| N | Mean RMSE | Median | P10 | P90 | Maximum |
|---|---:|---:|---:|---:|---:|
| 1 | 0.102905 | 0.031837 | 0.017847 | 0.280026 | 0.795102 |
| 2 | 0.097064 | 0.027207 | 0.015328 | 0.277356 | 0.795650 |
| 3 | 0.084982 | 0.018747 | 0.010747 | 0.269715 | 0.803842 |
| 4 | 0.061542 | 0.013530 | 0.008608 | 0.195633 | 0.776282 |
| 5 | 0.036179 | 0.011142 | 0.007398 | 0.179752 | 0.567554 |
| 6 | 0.023130 | 0.009191 | 0.006222 | 0.023994 | 0.569835 |
| 7 | 0.015796 | 0.007494 | 0.005491 | 0.018411 | 0.295057 |
| 8 | 0.011089 | 0.005921 | 0.004463 | 0.011950 | 0.208221 |
| 9 | 0.006031 | 0.004209 | 0.003365 | 0.007813 | 0.120141 |
| 10 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

All state-level error curves are preserved in `error_curves.csv`.

## Signal bins — primary delta=0.01

| Bin | Actual signal min/max | States | Counts at N*=1..10 | Mean N* | Median N* |
|---|---|---:|---|---:|---:|
| 1 | 0.927501 / 1.023711 | 155 | 0, 3, 28, 42, 38, 24, 11, 8, 0, 1 | 4.793548 | 5.000000 |
| 2 | 1.024006 / 1.061323 | 154 | 0, 1, 10, 34, 33, 30, 15, 21, 5, 5 | 5.720779 | 5.000000 |
| 3 | 1.061415 / 1.097964 | 154 | 0, 1, 5, 24, 34, 28, 31, 19, 8, 4 | 6.051948 | 6.000000 |
| 4 | 1.098384 / 1.146884 | 154 | 0, 0, 5, 8, 21, 41, 33, 26, 8, 12 | 6.681818 | 7.000000 |
| 5 | 1.147151 / 1.390451 | 155 | 0, 0, 1, 7, 12, 29, 35, 16, 30, 25 | 7.470968 | 7.000000 |

Frozen pooled bin boundaries: [1.023770132321523, 1.0613597443962304, 1.0982156694868799, 1.1470979099602]. Equal scores stay together; empty bins remain visible.

## Per-task association — primary delta=0.01

| Task | States | Mean N* | Median N* | rho | Undefined reason |
|---|---:|---:|---:|---:|---|
| libero_10/task3 | 38 | 6.078947 | 6.000000 | 0.387909 |  |
| libero_10/task4 | 39 | 5.435897 | 5.000000 | 0.457077 |  |
| libero_10/task5 | 31 | 5.322581 | 5.000000 | 0.000824 |  |
| libero_10/task6 | 71 | 6.140845 | 6.000000 | 0.539844 |  |
| libero_10/task7 | 41 | 6.243902 | 6.000000 | 0.519777 |  |
| libero_10/task8 | 63 | 5.253968 | 5.000000 | 0.137295 |  |
| libero_10/task9 | 44 | 6.477273 | 6.500000 | 0.210909 |  |
| libero_goal/task3 | 44 | 7.068182 | 7.000000 | 0.519264 |  |
| libero_goal/task4 | 15 | 6.133333 | 6.000000 | 0.096735 |  |
| libero_goal/task5 | 22 | 6.090909 | 6.000000 | 0.415564 |  |
| libero_goal/task6 | 17 | 7.117647 | 7.000000 | -0.027349 |  |
| libero_goal/task7 | 32 | 8.375000 | 9.000000 | 0.816534 |  |
| libero_goal/task8 | 12 | 5.833333 | 6.500000 | 0.490109 |  |
| libero_goal/task9 | 22 | 7.318182 | 7.000000 | 0.112011 |  |
| libero_object/task3 | 22 | 5.181818 | 5.000000 | 0.622281 |  |
| libero_object/task4 | 23 | 5.260870 | 5.000000 | 0.567334 |  |
| libero_object/task5 | 20 | 5.750000 | 6.000000 | 0.514928 |  |
| libero_object/task6 | 23 | 5.652174 | 5.000000 | 0.581641 |  |
| libero_object/task7 | 22 | 5.409091 | 5.000000 | 0.812397 |  |
| libero_object/task8 | 25 | 5.880000 | 5.000000 | 0.660356 |  |
| libero_object/task9 | 18 | 5.111111 | 5.000000 | 0.513857 |  |
| libero_spatial/task3 | 19 | 7.947368 | 8.000000 | 0.535016 |  |
| libero_spatial/task4 | 21 | 6.095238 | 6.000000 | 0.448519 |  |
| libero_spatial/task5 | 15 | 7.066667 | 7.000000 | -0.568799 |  |
| libero_spatial/task6 | 18 | 6.055556 | 6.000000 | 0.265290 |  |
| libero_spatial/task7 | 21 | 5.571429 | 6.000000 | 0.510565 |  |
| libero_spatial/task8 | 15 | 6.666667 | 7.000000 | 0.439613 |  |
| libero_spatial/task9 | 19 | 6.368421 | 6.000000 | 0.286688 |  |

## Task dependence within the same signal ranges

| Bin | Tasks with >=3 states | Min/max task mean N* | Spread | Min/max task median N* | Spread |
|---|---:|---|---:|---|---:|
| 1 | 20 | 3.571429 / 7.000000 | 3.428571 | 3.000000 / 7.000000 | 4.000000 |
| 2 | 23 | 4.250000 / 7.500000 | 3.250000 | 4.000000 / 8.000000 | 4.000000 |
| 3 | 24 | 4.700000 / 9.000000 | 4.300000 | 4.000000 / 10.000000 | 6.000000 |
| 4 | 24 | 5.500000 / 8.333333 | 2.833333 | 5.000000 / 9.000000 | 4.000000 |
| 5 | 13 | 5.666667 / 9.047619 | 3.380952 | 6.000000 / 9.000000 | 3.000000 |

All task/bin cells, including empty and small cells, are in `task_bins.csv`. A shared interval does not imply identical signal values; this is descriptive heterogeneity, not a causal task effect or a calibrated allocator.

## Non-monotonicity

- strict: 283/772 curves (0.366580); 382 adjacent rises.
- above_1e-6: 283/772 curves (0.366580); 382 adjacent rises.

Maximum upward RMSE jump per curve: mean=0.000749, median=0.000000, p95=0.003697, maximum=0.038117.

| Delta | Conservative label differs from first hit | Mean extra steps | Maximum extra steps |
|---|---:|---:|---:|
| 0.01 | 8 | 0.027202 | 4 |
| 0.005 | 0 | 0.000000 | 0 |
| 0.02 | 17 | 0.047927 | 3 |
| 0.04 | 8 | 0.024611 | 3 |

All secondary-threshold task/bin results are in `SUMMARY.json` and CSV artifacts. Constant N* produces undefined rho, not evidence of positive association. The prior comes from the collected full-policy rollout, not a recursively run reduced-compute policy; offline oracle savings do not establish closed-loop success. Transitions within episodes are dependent. The final PROMISING / PARTIAL / WEAK verdict requires review of actual measured sweeps.
