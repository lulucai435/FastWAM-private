# E10 / E12 / E16 timing implications

Completed and independently rechecked. Job **pt-hs3hry77** succeeded on 2026-09-22
at 02:20:52 +08, with one **H100 80GB**, PyTorch 2.7.1+cu128, CUDA 12.8, zero
retries. No scientific episodes were rerun, no training/adaptive reuse was added,
and H=32, N=10, start sigma=1, sigma shift=5 were unchanged.

**Bottom line:** a steady-state plan takes **83.87 ms** on average. Two/six
cached actions provide enough simulator wall-clock headroom in this benchmark.
The single-seed RGB probe costs **0.879 plans**; the VAE-feature probe costs
**1.281 plans**, so reliability checking is a substantial inference expense.

## Matched 36-episode comparison

| Setting | SR | Planner calls | Normal Action-DiT NFE | Planning time, benchmark estimate* | Historical normal rollout wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| E10 | 35/36 (97.22%) | 558 | 5,580 | 46.52 s | Not separately logged |
| E12 | 35/36 (97.22%) | 472 | 4,720 | 39.35 s | Not separately logged |
| E16 | 33/36 (91.67%) | 408 | 4,080 | 33.97 s | Not separately logged |

Calls/episode: **15.50 / 13.11 / 11.33**. Historical normal model-inference time
and environment-step time were **not separately logged for any setting**.

*Estimates multiply each suite's historical planner count by its measured
frozen-state mean planning latency, including preprocessing/action conversion.
They are **not recovered historical inference durations**, GPU-only times, or
measured end-to-end speedups. Only one frozen state per suite was benchmarked.

- **E12 vs E10:** measured calls/NFE decrease **15.41%**; estimated planning
  saving **7.17 s (15.41%)** across 36 episodes.
- **E16 vs E10:** measured calls/NFE decrease **26.88%**; estimated planning
  saving **12.55 s (26.98%)**. The estimate differs slightly because suite
  latencies and the distribution of calls differ.
- **Measured historical model-time and rollout-time reductions: unavailable.**
  No clean wall-clock speedup can be claimed from the old aggregate timers.

The frequency-only references, 16.67% and 37.5%, are not measured speedups.
Actual executed control-action counts were 5,445 / 5,487 / 6,295; trajectories,
termination and final partial chunks differ. E10's additional successful
`libero_10/task1/ep3` (24 plans) is excluded: matched E10 has **558**, not 582,
plans. Exact initial-state equality was verified across the 108 matched records.

## Normal planning latency

All values below are milliseconds. The total uses **40 uninstrumented**
steady-state samples; components use 20 separate synchronized diagnostic calls.

| Quantity | Mean | Median |
| --- | ---: | ---: |
| **Full planning call, uninstrumented** | **83.87** | **83.24** |
| Video-DiT observation prefill | 7.16 | 7.09 |
| Video token preparation | 0.59 | 0.59 |
| Action-DiT, sum of 10 forward calls | 46.20 | 46.12 |
| Observation VAE encode | 5.56 | 5.53 |
| Text encoding, recomputed each plan | 19.21 | 19.16 |
| Remaining preprocessing / integration / copies / Python overhead | 12.56 | 12.48 |

Component means sum to the **instrumented** total, 91.27 ms, not the normal
83.87 ms total: extra synchronization perturbs timing. The residual “remaining”
bucket also contains instrumentation overhead. It is not a separately isolated
preprocessing measurement. Normal total P25/P75: **82.53 / 84.63 ms**.

Image extraction/resize, proprio normalization, uncached text encoding, VAE,
prefill, all ten Action forwards and Euler updates, CPU action transfer and
execution conversion are included. Simulator state-vector extraction is outside
the frozen-input timer. Four-seed probes, cache exports, audit serialization,
video saving and offline analysis are excluded from normal planning.

Model load (**103.17 s**) and all warm-up calls are excluded. The first state's
three warm-up calls took **86.38 s / 1.02 s / 85.79 ms**; later samples are
steady-state. All four benchmark actions reproduced the logged actions exactly
(normalized-action RMSE=0).

## Latency-buffer check

Measured `env.step` wall-clock includes observations/rendering through the
original **OSMesa** backend; reset/settling and the first ten actions are outside
timing. No video-FPS or nominal robot-rate conversion is used.

| Cached actions | Mean wall-clock | Median wall-clock | T_plan / T_actions, means | Ratio of medians |
| --- | ---: | ---: | ---: | ---: |
| 2 | 250.61 ms | 248.52 ms | **0.335** | 0.335 |
| 6 | 757.80 ms | 749.24 ms | **0.111** | 0.111 |

**Both reuse-2 and reuse-6 have meaningful headroom here:** mean slack is about
**167 ms** and **674 ms**. Per-suite mean ratios are 0.255–0.468 for two actions
and 0.084–0.156 for six, all below one. This is a necessary timing condition for
hiding planning **in principle**, not demonstrated asynchronous speedup or proof
that a plan computed from an earlier observation remains valid. The result is
specific to these simulator/rendering conditions, not a real-robot guarantee.

## Single-seed E12 reliability probe

One seed-0 future Video forward uses the earlier observation's cached KV; no
new observation prefill or Action-DiT call is included. Exact C0 causal decode
and residual helpers score only +4/+8/+12 frames. This is an **eager helper-path
benchmark with CPU transfers**, not the four-seed audit or an optimized deployment.

| Online path | Mean | Median | C_probe / T_plan, means |
| --- | ---: | ---: | ---: |
| RGB residual | **73.72 ms** | 73.62 ms | **0.879** |
| VAE-feature residual | **107.44 ms** | 106.83 ms | **1.281** |

Separate component means: future Video **30.87 ms**, decode **35.72 ms**,
realized-frame preprocessing **1.83 ms**, RGB residual **5.44 ms**, or feature
extraction plus residual **37.93 ms**. The feature path includes six independent
single-frame VAE encodes (three predicted, three realized). Component sums and
uninterrupted totals differ slightly because they are separate timing passes.

Cache-export plan minus ordinary plan measured −0.20 ms by pooled means and
+0.13 ms by medians; this small incremental cost is **not resolved reliably**
by the sequential samples, not a negative overhead or proof of zero cost.

Compute break-even requires **more than 0.879 avoided full plans per RGB probe**,
or **1.281 per feature probe**, before other overheads. If a probe can avoid at
most one full plan, the measured feature path cannot break even on inference
cost alone. Latency hiding and net compute saving are distinct questions;
no conditional-reuse policy or accuracy claim is established here.

## Evidence and scope

Four frozen E12 states (task 0, episode 0, plan 0; one per suite), ten normal
timing samples each, five probe samples/path/state, and five measured short
simulator fragments/state plus warm-up. This is not a census of historical
state-dependent latencies. Repeated fragments are not new episode-SR trials.

Old task-duration sums are 1,452.55 s (E10, **37** recorded episodes), 1,454.94 s
(E12), and 1,486.82 s (E16). They mix synchronous audit work, setup/reset, I/O,
video saving and possible compile/warm-up; they cannot supply normal rollout
time. Offline decoding/features/statistics are also excluded from controller
timing. File timestamps cannot recover the missing decomposition.

Evidence: [historical records and hashes](RECOVERED.json),
[raw benchmark](</data/ckpt/FastWAM/audits/20260922_timing_e10_e12_e16_v1/RESULT.json>),
[full statistics](SUMMARY.json), [independent recheck](RESULT_RECHECK.json),
[frozen code/input manifest](frozen_v1/MANIFEST.json), and
[platform terminal status](JOB_STATUS.json). All 213 frozen source files were
rehash-verified. Six CPU tests passed. Completed-job log streaming had expired;
runtime samples, hashes and platform status were verified, but raw console logs
could not be recovered. No replacement job was submitted.
