# Closed-loop previous-action refinement audit — final results

Job `pt-g91h9y1l` completed successfully on 2026-09-22. All 108 new full episodes
and 558 offline baseline input replays passed a separate CPU recheck of the raw records.

## Conclusion

The previous-action tail did not improve this matched evaluation. Zero-prior N2
achieved 35/36 successes, versus 33/36 for Previous-prior N2. Both use sigma=0.75
and proper N=2 sampling. The two discordant episodes both favor zero prior;
there are no previous-prior-only successes. Thus this audit does not support
the claim that the previous tail preserves Full-N10 success better than zero prior.

Zero-prior N2 matched the baseline aggregate SR and reduced measured total planning
time by 29.07%. This is a 36-episode observation, not proof of statistical equivalence
or generalization. It fails a different episode from the historical baseline.

## Main comparison

| Method | Post-bootstrap sigma | NFE/plan | Prior | Success | SR | Steady plan mean (ms) | Total planning (s) | Total speedup | Time reduction |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing Full N10 | 1.00 | 10 | None | 35/36 | 97.22% | 83.87 historical; 84.49 replay | 47.146 | 1.000x | 0.00% |
| Cold N2 | 1.00 | 2 | None | 34/36 | 94.44% | 56.98 | 33.549 | 1.405x | 28.84% |
| Zero-prior N2 | 0.75 | 2 | Zero | 35/36 | 97.22% | 56.87 | 33.439 | 1.410x | 29.07% |
| Previous-prior N2 | 0.75 | 2 | Own previous tail | 33/36 | 91.67% | 56.98 | 37.506 | 1.257x | 20.45% |

Each new episode begins with exactly one Full-N10 plan; every subsequent plan is N2.
Totals include all 36 bootstrap calls per method. Steady-state means exclude bootstrap.
Speedup = 47.1456497069 s / method total; reduction = 1 - method total / 47.1456497069 s.

The denominator is newly measured, CUDA-synchronized offline inference on the 558
saved observations from the old E10 trajectory. It is not historical timestamps and
not 558 multiplied by the historical 83.87 ms mean. Baseline environments were not rerun.
No N10 teacher was queried on new-policy states after bootstrap.

## Timing and compute accounting

| Method | Planner calls | Action NFE | Bootstrap calls | Bootstrap planning (s) | Steady Action range mean (ms) | Steady plan median (ms) | Steady plan p25–p75 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full N10 offline replay | 558 | 5580 | N/A | N/A | 39.721 | 84.100 | 83.936–84.512 |
| Cold N2 | 569 | 1426 | 36 | 3.178 | 8.833 | 56.540 | 55.981–57.496 |
| Zero-prior N2 | 569 | 1426 | 36 | 3.127 | 8.814 | 56.239 | 55.896–57.238 |
| Previous-prior N2 | 639 | 1566 | 36 | 3.146 | 8.824 | 56.370 | 56.094–57.234 |

All measurements use the same H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8.
Complete-plan timers include preprocessing, prior construction, model inference,
action conversion and the instrumentation synchronization overhead. Action-range
timers span first through last Action-DiT forward including internal loop overhead.
They are not pure kernel times. Validation, JSON/I/O, environment stepping, model
loading and all 12 warm-up calls (48 Action NFE) are excluded. Every measured plan
has zero new compiled graphs. The Action range adds two synchronization boundaries.

Each method follows its own closed-loop trajectory, so total speedup reflects both
latency per call and the number of calls needed before success/max-step termination.
Previous prior uses 639 calls versus zero prior's 569, despite nearly identical
N2 per-call latency. Full-planning speedup is not the 10/2 NFE ratio.

## Per-suite success

| Suite | Existing Full N10 | Cold N2 | Zero-prior N2 | Previous-prior N2 |
| --- | ---: | ---: | ---: | ---: |
| libero_spatial | 9/9 (100.00%) | 9/9 (100.00%) | 9/9 (100.00%) | 9/9 (100.00%) |
| libero_object | 9/9 (100.00%) | 8/9 (88.89%) | 9/9 (100.00%) | 9/9 (100.00%) |
| libero_goal | 9/9 (100.00%) | 8/9 (88.89%) | 8/9 (88.89%) | 8/9 (88.89%) |
| libero_10 | 8/9 (88.89%) | 9/9 (100.00%) | 9/9 (100.00%) | 7/9 (77.78%) |

## Per-task success (three initial states each)

| Suite/task (zero-based) | Task instruction | Full N10 | Cold N2 | Zero prior | Previous prior |
| --- | --- | ---: | ---: | ---: | ---: |
| libero_10/task0 | put both the alphabet soup and the tomato sauce in the basket | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_10/task1 | put both the cream cheese box and the butter in the basket | 2/3 | 3/3 | 3/3 | 2/3 |
| libero_10/task2 | turn on the stove and put the moka pot on it | 3/3 | 3/3 | 3/3 | 2/3 |
| libero_goal/task0 | open the middle drawer of the cabinet | 3/3 | 2/3 | 2/3 | 2/3 |
| libero_goal/task1 | put the bowl on the stove | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_goal/task2 | put the wine bottle on top of the cabinet | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_object/task0 | pick up the alphabet soup and place it in the basket | 3/3 | 2/3 | 3/3 | 3/3 |
| libero_object/task1 | pick up the cream cheese and place it in the basket | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_object/task2 | pick up the salad dressing and place it in the basket | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_spatial/task0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_spatial/task1 | pick up the black bowl next to the ramekin and place it on the plate | 3/3 | 3/3 | 3/3 | 3/3 |
| libero_spatial/task2 | pick up the black bowl from table center and place it on the plate | 3/3 | 3/3 | 3/3 | 3/3 |

Per-task fractions correspond to 3/3=100%, 2/3=66.67%, 1/3=33.33%, 0/3=0%.

## Matched failures and attribution

- Historical Full N10: `libero_10/task1/initial2`.
- Cold N2: `libero_object/task0/initial0`; `libero_goal/task0/initial1`.
- Zero-prior N2: `libero_goal/task0/initial1`.
- Previous-prior N2: `libero_goal/task0/initial1`; `libero_10/task1/initial2`; `libero_10/task2/initial1`.

All six new-policy failures reached the unchanged suite step limit; they are not
crashes or incomplete episodes. Zero vs previous: 33 both succeed, 1 both fail,
2 zero-only successes, 0 previous-only successes. Previous-prior SR is 5.56 percentage
points lower on this sample. Two discordant pairs are insufficient for a broad
statistical claim about the prior. No transitions are counted as independent episodes.

## Sampler and ownership checks

- All candidates use independently constructed proper schedules, never an N10 prefix.
- Cold N2 ideal sigma nodes: `[1, 5/6, 0]`.
- Zero/previous N2 ideal sigma nodes: `[0.75, 15/28, 0]`.
- Released BF16 timestep/delta casting is preserved. The ideal grid ends at zero;
  summing quantized deltas can leave a small rounding residual, logged rather than hidden.
- Every prior is checked in normalized action space: own previous `A[10:32]` maps
  exactly onto positions `[0:22]`, and positions `[22:32]` are zero.
- Initialization is checked against the actual seed-42 noise: cold `epsilon`, zero
  `0.75*epsilon`, previous `0.25*prior + 0.75*epsilon`.
- Every episode resets and receives its own N10 bootstrap. Later previous priors
  come only from that episode's own last generated normalized chunk.
- Every executed action matches the generated prefix; replanning occurs after ten
  executed actions, with only the final successful chunk allowed to be shorter.
- Future probes, predicted-future RGB decoding, R_t, adaptive N/sigma, ensembling,
  training and post-bootstrap N10 teacher queries are absent.

Runtime example: `libero_spatial/task0/initial0`, first post-bootstrap plan:

| Method | Actual BF16 timesteps | Actual BF16 deltas | Quantized delta-sum endpoint |
| --- | --- | --- | ---: |
| Cold N2 | `[1000.0, 832.0]` | `[-0.1669921875, -0.83203125]` | 0.0009765625 |
| Zero-prior N2 | `[752.0, 536.0]` | `[-0.2138671875, -0.53515625]` | 0.0009765625 |
| Previous-prior N2 | `[752.0, 536.0]` | `[-0.2138671875, -0.53515625]` | 0.0009765625 |

Max historical bootstrap RMSE: 0.
Max historical baseline-replay RMSE: 0.
Both are below the predeclared 0.001 tolerance; replay noise, initial flow and
timesteps/deltas match the saved baseline records exactly.

## Provenance and artifacts

- Raw output: `/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v3`.
- [Recomputed summary](RESULT_RECHECK.json).
- [Completion checks and runtime examples](COMPLETION_AUDIT.json).
- [Terminal job metadata](launch_v3/JOB_STATUS.json).
- [Submission configuration](launch_v3/submission.json).
- [Frozen harness manifest](frozen_v1/MANIFEST.json).
- [Protocol](PROTOCOL.md).
- Frozen harness: `a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20`.
- Protected model/evaluator: `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`.
- The earlier v1/v2 attempts were stopped; their artifacts were not pooled into v3.
- The cluster-operations skill required durable outputs, pinned source, exact job
  identity/resource checks and terminal artifact verification before declaring success.
