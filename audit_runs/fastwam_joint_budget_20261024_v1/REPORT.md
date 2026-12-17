# FastWAM video/action factorial experiment

Offline RoboTwin replay: 12 known tasks, 12 held-out episodes, 409 states. No SR or learned selector.
Wall: per-state median of 3 repeats, then mean. Error: same-input native Full reference.

| Action/video | Wall ms | RMSE first8 | P90 RMSE first8 | Fresh calls |
|---|---:|---:|---:|---:|
| full_p1 | 58.731 | 0.003428 | 0.004133 | 409 / 409 |
| full_p2 | 55.617 | 0.045332 | 0.142492 | 219 / 409 |
| full_p3 | 54.482 | 0.076843 | 0.205485 | 153 / 409 |
| full_p4 | 54.149 | 0.097219 | 0.282132 | 119 / 409 |
| global25_p1 | 50.936 | 0.003447 | 0.004134 | 409 / 409 |
| global25_p2 | 47.684 | 0.045340 | 0.142710 | 219 / 409 |
| global25_p3 | 46.673 | 0.076853 | 0.205577 | 153 / 409 |
| global25_p4 | 46.335 | 0.097237 | 0.281876 | 119 / 409 |
| global50_p1 | 42.948 | 0.003565 | 0.004432 | 409 / 409 |
| global50_p2 | 39.860 | 0.045453 | 0.143126 | 219 / 409 |
| global50_p3 | 38.794 | 0.076943 | 0.205726 | 153 / 409 |
| global50_p4 | 38.266 | 0.097371 | 0.283280 | 119 / 409 |

Interaction: I = action(video stale, BAC) - action(video stale, Full) - action(video fresh, BAC) + action(video fresh, Full).
Joint MSE exceeding the sum of individual MSEs can arise from error alignment alone; see the separate additive-error prediction and excess terms in RESULTS.json.
Feature drifts are descriptive, computed outside timing. This does not measure a deployable selector or JEPA predictor.
Action modes run on independently allocated GPUs of the same verified model/software. Between-worker contention can affect absolute latency; same-job fresh-normalized ratios are also reported.
CUDA component spans come from a separate instrumented pass, not the normal wall measurement.
