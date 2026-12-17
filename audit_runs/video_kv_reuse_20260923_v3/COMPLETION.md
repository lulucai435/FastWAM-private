# Video-KV audit completion

Job `pt-7hlknbmx` succeeded on 2026-09-23 at 16:46:16 +08:00.
Worker runtime was 12 minutes 26 seconds, including initialization and analysis.
Hardware/framework: NVIDIA H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8.

The frozen analyzer was rerun read-only on the control CCI. All 522 transitions,
36 episodes, 12 tasks, and 69 failed-episode transitions passed verification.
Recomputed SUMMARY.json and rendered RESULTS.md matched the saved files exactly.
The evaluated sweep used 4176 planner calls and 22968 Action-DiT evaluations,
excluding separately recorded setup and warmup. No new environment episode was run.

## Results

| Metric | Full N10 | Zero N1, sigma 0.5 |
| --- | ---: | ---: |
| Mean normalized K10 action RMSE | 0.306917 | 0.302989 |
| Median normalized K10 action RMSE | 0.268764 | 0.266204 |
| Fraction K10 RMSE < 0.01 | 7.09% | 7.09% |
| Fraction K10 RMSE < 0.02 | 8.24% | 8.24% |
| Fraction K10 RMSE < 0.05 | 11.30% | 11.30% |
| Mean fresh planning, ms | 84.613 | 51.142 |
| Mean reused-KV planning, ms | 77.316 | 44.071 |
| Reduction of mean planning latency | 8.62% | 13.83% |

Same-KV replay error was exactly zero. Fixed wrong-task KV produced approximately
1.97 times the mean K10 error of the previous-observation KV, with larger error on
89.85% / 89.66% of transitions for N10 / N1 respectively.

Cheap latent drift reflected aggregate relative KV drift (pooled Spearman about
0.74-0.75), but its association with K10 action error was weak (pooled about
0.16-0.19; task-demeaned about 0.20-0.23) and varied across tasks.
These measurements do not establish a safe reuse gate. Unconditional one-interval
KV reuse has appreciable action discrepancies despite a measured latency saving.
No deployment threshold was selected and no closed-loop success claim is made.
Genuine stale KV can implicitly encode old proprio; explicit Action conditioning
remains current. Timing includes synchronization overhead and repeated text encoding.

## Artifacts

- [Full English report](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/RESULTS.md)
- [Machine-readable summary](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/SUMMARY.json)
- [Collection manifest](/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3/COLLECTION_COMPLETE.json)

Historical v1/v2 artifacts were preserved. No additional GPU job was submitted.
