# Full BAC mechanisms on FastWAM

Pinned official ACS + submodule residual caching + BUA top-5. Global calibration on 36 historical states.
FastWAM port, not reproduction of original DP-T benchmark. No closed-loop SR. Test episodes differ; tasks are shared.

Selected: bac_m7_k5; validation quality gate: True.

| Method | Model wall ms | Action ms | Mean action RMSE | P90 RMSE |
|---|---:|---:|---:|---:|
| eager_full | 302.3271 | 273.4857 | 0.0000000 | 0.0000000 |
| compile_graph_full | 92.7564 | 37.7669 | 0.0036303 | 0.0044306 |
| compile_graph_whole50 | 76.1065 | 21.2801 | 0.0039834 | 0.0051406 |
| compile_graph_bac_m7_k0 | 83.3111 | 26.8960 | 0.0038142 | 0.0046764 |
| compile_graph_bac_m7_k5 | 82.7043 | 27.1556 | 0.0038646 | 0.0047040 |

BAC model-wall reduction vs CG Full: 10.84%.
BAC model-wall reduction vs CG whole50: -8.67%.
Test mean AND P90 RMSE no worse than whole50: True.
All RMSE values reference native eager. Speed is measured, not inferred from cache fraction.
Cannot infer SR preservation, superiority at matched SR, or unseen-task generalization.
