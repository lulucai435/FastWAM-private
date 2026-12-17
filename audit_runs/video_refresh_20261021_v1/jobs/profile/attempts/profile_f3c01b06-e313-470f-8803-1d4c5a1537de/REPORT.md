# Video-side profiling with action Global50

Normal wall and instrumented coarse spans are separate passes. Text caching is a separate exact-computation control.
| Method | Model wall ms | VAE ms* | Text ms* | Video prepare ms* | Video prefill ms* | Action ms* |
|---|---:|---:|---:|---:|---:|---:|
| global50 | 78.306 | 5.577 | 17.172 | 0.587 | 24.991 | 21.406 |
| video_cg | 60.681 | 5.694 | 18.388 | 0.605 | 6.722 | 21.077 |
| video_cg_textcache | 42.059 | 5.555 | 0.003 | 0.426 | 6.710 | 21.095 |

* Separate instrumented event pass; do not add these columns to uninstrumented wall.
No SR measured; see numerical checks for compilation deviation.
