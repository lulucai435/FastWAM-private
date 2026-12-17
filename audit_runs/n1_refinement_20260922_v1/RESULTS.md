# Matched closed-loop N1 audit

Exactly four new methods, each 12 tasks × 3 initial states = 36 complete episodes.
H32, E10, seed42, shift5 and released model/preprocessing settings are unchanged.
All new episodes use one Full-N10 bootstrap, then only their assigned N1 policy.

## Main comparison

| Method | Sigma after bootstrap | NFE | Prior | Success / 36 | SR | Steady plan mean (ms) | Total planning (s) | Speedup vs N10 | Reduction |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing Full N10 | 1.00 | 10 | none | 35/36 | 97.22% | 84.490 | 47.145650 | 1.000x | 0.00% |
| Existing Zero N2 | 0.75 | 2 | zero | 35/36 | 97.22% | 56.869 | 33.438704 | 1.410x | 29.07% |
| Zero N1 | 0.75 | 1 | zero | 34/36 | 94.44% | 53.772 | 34.417265 | 1.370x | 27.00% |
| Previous N1 | 0.75 | 1 | previous | 35/36 | 97.22% | 53.846 | 31.843387 | 1.481x | 32.46% |
| Zero N1 | 0.50 | 1 | zero | 35/36 | 97.22% | 53.337 | 31.122322 | 1.515x | 33.99% |
| Previous N1 | 0.50 | 1 | previous | 35/36 | 97.22% | 53.592 | 31.259085 | 1.508x | 33.70% |

Existing Cold N2 (34/36) and Previous-prior N2 (33/36) are also retained in
`SUMMARY.json`. No Full-N10 or N2 baseline rollout or offline replay was rerun.

The N10 denominator reuses the previously measured 558-input offline replay total,
not an NFE ratio or 558 times an average. It was measured in an earlier job.
The runner requires the same GPU model, PyTorch and CUDA versions; cross-job
load/clock variation remains a timing limitation. Historical standalone N10 mean
was 83.87 ms; the table uses its existing full-replay mean. Total N1 time includes
all 36 N10 bootstrap calls and excludes environment actions, loading, warm-up,
compilation, validation and serialization. Steady-state latency excludes bootstrap.

## Per-method inference accounting

| Method | Planner calls | Action NFE | Bootstrap seconds | N1 Action mean (ms) | N1 plan median (ms) | N1 plan p25–p75 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zero_prior_n1_s075 | 615 | 939 | 3.283018 | 5.438 | 53.365 | 53.067–53.913 |
| previous_prior_n1_s075 | 567 | 891 | 3.250953 | 5.349 | 53.601 | 53.259–54.138 |
| zero_prior_n1_s050 | 561 | 885 | 3.120170 | 5.102 | 52.912 | 52.637–53.655 |
| previous_prior_n1_s050 | 561 | 885 | 3.123410 | 5.093 | 53.146 | 52.828–53.609 |

Action-range wall time includes the internal sampler-loop overhead. Complete-plan
time includes preprocessing, prior construction, inference and action conversion.
Both use CUDA synchronization, including the same extra Action-range synchronization
boundaries as the existing timing baseline. Totals reflect trajectory lengths as well
as per-call speed. No measured planning call is allowed to compile a new graph.

## Matched prior attribution

| Sigma | Both succeed | Zero only | Previous only | Both fail | Previous minus zero SR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 34 | 0 | 1 | 1 | +2.78 percentage points |
| 0.50 | 34 | 1 | 1 | 0 | +0.00 percentage points |

### s075: discordant episodes (zero-based task/initial-state IDs)

Previous-only successes: `[["libero_10", 1, 2]]`.
Zero-only successes: `[]`.

### s050: discordant episodes (zero-based task/initial-state IDs)

Previous-only successes: `[["libero_goal", 0, 1]]`.
Zero-only successes: `[["libero_10", 1, 2]]`.

These are paired descriptive results from 36 full episodes, not independent
replanning-transition samples or proof of statistical equivalence. Compare prior
benefit within each sigma; reducing sigma also changes the noise level, not only
the prior weight. Per-suite and per-task SR are available in `SUMMARY.json`.

## Verified policy invariants

- Each post-bootstrap sampler has exactly one Action forward and delta=-sigma:
  proper 0.75→0 or 0.50→0, never a prefix of an N10 schedule.
- Previous prior is exactly `[own_previous_A[10:32], zeros(10,7)]` in normalized space.
- Initial states are exactly 0.75*epsilon, 0.25*p+0.75*epsilon, 0.5*epsilon,
  or 0.5*p+0.5*epsilon as assigned. Seed42 CPU-local noise is unchanged.
- All generated/executed prefixes, cadence, initial states, bootstrap outputs,
  full-episode termination, artifact hashes and zero in-timer compilation are checked.
- No post-bootstrap N10 teacher, R_t, future Video-DiT probe, predicted-future RGB
  decode, adaptive N/sigma, conditional prior gating, training or extra sweep.

## Interpretation and completion

The authorized job `pt-632p5jom` succeeded on 2026-09-22 at 21:03:13 Asia/Shanghai.
All 144 raw episodes were independently rechecked on CPU after collection; the
recomputed summary and worker report exactly matched the saved artifacts.

**Is one Action-DiT refinement step sufficient?** On this particular matched
36-episode set, after an N10 bootstrap, three of the four fixed N1 methods achieve
35/36 successes, the same aggregate count as the existing N10 and Zero N2
baselines. Zero N1 at sigma 0.75 achieves 34/36. This supports one-step refinement
as a promising setting on these tasks; it does not establish general equivalence,
and it is not an all-N1-from-reset evaluation.

**Does reducing sigma from 0.75 to 0.50 make the previous-action prior more
beneficial?** Not in the aggregate results here. At 0.75, previous prior rescues one
episode and loses none relative to zero prior (+1/36). At 0.50, it rescues one
episode but loses another (net 0/36). Increasing the prior coefficient therefore
does not produce a larger observed net gain. These few discordant episodes cannot
establish a reliable causal mechanism or broad superiority.

The paired differences use full episodes from matched initial states. After
actions diverge, the policies encounter different observations; these are not
same-control-state counterfactual comparisons. Likewise, identical aggregate SR
does not imply identical successful episode identities.

Zero N1 at sigma 0.50 has the lowest measured total planning time among the new
methods: 31.122322 s versus the existing measured N10 denominator of 47.145650 s
(1.515x, 33.99% reduction). This is a descriptive cross-job, trajectory-dependent
comparison, not evidence of a stable small timing advantage over Previous N1 at
0.50. All four steady complete-plan means are approximately 53–54 ms, while their
Action-DiT ranges are approximately 5.1–5.4 ms.

Actual BF16 post-bootstrap schedules were timestep [752], delta [-0.75] for sigma
0.75, and timestep [500], delta [-0.5] for sigma 0.50. The 752 value is BF16
quantization of the nominal timestep 750; the flow initialization and delta still
implement 0.75 to zero. Every N1 delta-sum endpoint was exactly zero.

Across all four methods, evaluated inference comprised 2,304 planner calls and
3,600 Action-DiT evaluations, including 144 N10 bootstraps and 2,160 N1 calls.
The separate pre-episode warm-up used 15 calls / 42 Action-DiT evaluations,
excluded from reported evaluation totals and timing. All bootstrap actions had
zero RMSE against their historical matched reference. No evaluated planning call
compiled a new graph.

See `COMPLETION_AUDIT.md`, `COMPLETION_AUDIT.json`, and
`FINAL_JOB_STATUS.json` for completion evidence. `RESULT_RECHECK.json` is the
exact recomputed worker summary. The original worker artifacts remain unchanged.
