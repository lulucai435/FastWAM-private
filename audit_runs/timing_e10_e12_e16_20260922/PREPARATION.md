# E10 / E12 / E16 timing preparation (historical draft)

Status: historical count recovery complete; authorized standalone GPU timing job
`pt-hs3hry77` submitted, initially STARTING. No timing results yet.
All comparisons use the same 36 initial states (12 tasks, four suites), H=32,
normal N=10, sigma shift=5. The scientific experiments are not rerun.

| Setting | SR | Planner calls | Calls/episode | Normal Action-DiT NFE | Historical normal model time | Historical normal rollout wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E10 | 35/36 (97.22%) | 558 | 15.50 | 5,580 | Not separately logged | Not separately logged |
| E12 | 35/36 (97.22%) | 472 | 13.11 | 4,720 | Not separately logged | Not separately logged |
| E16 | 33/36 (91.67%) | 408 | 11.33 | 4,080 | Not separately logged | Not separately logged |

Measured planner-call and normal Action-DiT NFE reductions are **15.41% for E12**
and **26.88% for E16**, relative to E10. These are not measured latency/speedup
percentages. The frequency-only references, 16.67% and 37.5%, assume equal
action counts and omit rounding/termination effects. Actual executed control
actions were 5,445 / 5,487 / 6,295. These are observed runs with different
trajectories and termination outcomes, not equal-work wall-clock benchmarks.

## Evidence and timing limits

[RECOVERED.json](RECOVERED.json) records every source episode, hash, planner count,
executed-action count, and exact initial-state equality across all three settings.
[recover.py](recover.py) reproduces the recovery. E10 has an additional successful
`libero_10/task1/ep3` with 24 plans: exclude it, leaving 558, not 582 plans.

Historical task-duration sums are 1,452.55 s (E10, **37** recorded episodes),
1,454.94 s (E12), and 1,486.82 s (E16). They are **not comparable normal rollout
times**: they include synchronous audit-only work, setup/reset, serialization,
video saving, and potentially first-call compile/warm-up. E10's extra episode
cannot be removed from task-level timing exactly. E12/E16 include four-seed
probes and auditing, which cannot be subtracted accurately from aggregate timers.
Environment-step time was not recorded separately. File timestamps and MP4 FPS
do not recover these missing intervals. Job-level offline decoding/features and
statistics must not be counted as controller time.

## Minimal benchmark protocol (authorized and submitted)

[benchmark.py](benchmark.py) uses the reviewed frozen C0 source and released
checkpoint, not a modified controller. One frozen state from each suite, task 0,
episode 0, plan 0: three initial warm-up calls then ten uninstrumented planning
samples per state. Normal planning includes image/proprio preprocessing, VAE,
**uncached text encoding**, Video observation prefill, all ten Action forwards,
integration, CPU transfer, and action conversion. Simulator state-vector
extraction is outside the frozen-input benchmark; image extraction is included.
Separate synchronized component passes cannot replace the uninstrumented total.

Five steady-state samples per state measure one seed-0 future probe, exact C0
decode, and residual. RGB and VAE-feature paths are separate; the feature path
includes independent single-frame encoding for all three predicted and realized
frames. This is a conservative eager helper-path benchmark, not an optimized
compiled deployment. Cache-export ownership-copy overhead is measured separately.
No M4 audit wrapper, hashing hooks, disk serialization, or statistical analysis is
inside the measured probe. Realized RGB is available at E12; the future prediction
uses the earlier state's observation cache, not future conditioning.

Short simulator fragments replay only fixed cached actions: reset, 30 settling
steps, then the first ten actions outside timing; measure cached actions 11–12
and 11–16. One warm-up and five measured fragments per state; no episode success
rates are recalculated. Environment stepping includes native observations/rendering
with the original OSMesa backend. No real-time pacing or video FPS conversion.

Pending: T_plan component mean/median, T_2actions, T_6actions, both headroom ratios,
single-seed C_probe/T_plan, and benchmark-based standardized inference-time
estimates. Any count × benchmark-latency totals must be labeled **estimates**, not
recovered historical timings. Historical measured normal-time reductions remain
unavailable; do not infer them from contaminated task/job durations.

Preparation check: six CPU tests passed, covering historical counts and exact
initial-state pairing, synchronization boundaries, instrumentation restoration,
summary statistics, warm-up exclusion, and rejection of incomplete/invalid timing
inputs. These are **not CUDA runtime validation**. [summarize.py](summarize.py)
is ready to compute measured latency ratios and explicitly labeled, per-suite
call-count × frozen-state-latency estimates once a complete benchmark exists.
The user authorized the exact one-GPU SPOT / 30-minute / zero-retry target.
[submission.json](submission.json) records the verified resources and AFS mount;
[frozen_v1/MANIFEST.json](frozen_v1/MANIFEST.json) pins benchmark files and inputs.
