# Oracle Dynamic-N closed-loop audit — completed

On the selected 12 LIBERO tasks, **oracle proper-N sampling at delta=.01 matches
fixed N=10's observed global success (35/36, 97.22%)**, with mean selected N=4.873
and **51.27% theoretical Action-DiT NFE reduction**. This is evidence that the
mechanism can work on this sample, not a statistical equivalence claim or proof
that every task preserves success. No practical predictor was used or trained.

ACP Spot job `pt-8yi7timo` succeeded at 2026-09-15 01:46:06 Asia/Shanghai, on one
verified H100 80GB HBM3 / PyTorch 2.7.1+cu128, with no retries. Source, image,
mount, and preflight details are in [submission record](../audit_runs/oracle_dynamic_n_20260915_v7/SUBMISSION.md).

## Scope and success

Four suites, task IDs 0–2 in each, three matched initial states per task. These
are **12 selected tasks, not all 40 tasks in the four full suites**. Both methods
use the released `libero_uncond_2cam224.pt`, seed 42, action horizon 32,
E=10 executed actions, sigma shift 5, compiled inference, and binary gripper.
There are 36 episodes per method, 72 total.

| Suite | Fixed N=10 | Oracle delta=.01 |
|---|---:|---:|
| LIBERO-10 | 8/9 | 9/9 |
| LIBERO-Goal | 9/9 | 8/9 |
| LIBERO-Object | 9/9 | 9/9 |
| LIBERO-Spatial | 9/9 | 9/9 |
| Global | 35/36 (97.22%) | 35/36 (97.22%) |

| Suite/task | Task | Fixed | Oracle |
|---|---|---:|---:|
| libero_10/0 | Put alphabet soup and tomato sauce in basket | 3/3 | 3/3 |
| libero_10/1 | Put cream cheese box and butter in basket | 2/3 | 3/3 |
| libero_10/2 | Turn on stove and put moka pot on it | 3/3 | 3/3 |
| libero_goal/0 | Open cabinet middle drawer | 3/3 | 2/3 |
| libero_goal/1 | Put bowl on stove | 3/3 | 3/3 |
| libero_goal/2 | Put wine bottle on cabinet | 3/3 | 3/3 |
| libero_object/0 | Put alphabet soup in basket | 3/3 | 3/3 |
| libero_object/1 | Put cream cheese in basket | 3/3 | 3/3 |
| libero_object/2 | Put salad dressing in basket | 3/3 | 3/3 |
| libero_spatial/0 | Put black bowl between plate and ramekin on plate | 3/3 | 3/3 |
| libero_spatial/1 | Put black bowl next to ramekin on plate | 3/3 | 3/3 |
| libero_spatial/2 | Put black bowl from table center on plate | 3/3 | 3/3 |

Failures differ: fixed `libero_10/task1/episode2`, oracle
`libero_goal/task0/episode1`. Of 36 matched pairs, 34 succeed under both methods,
one only under fixed and one only under oracle. The drawer regression warrants
attention in any larger confirmation study; equal global SR does not hide it.

## Selected compute

Oracle visited 550 control states. Mean N*=4.8727, median=4, P25/P75=3/6,
min/max=2/10. The trajectory plot shows that N varies within episodes, not just
between tasks.

| N* | Count | P(N*) |
|---:|---:|---:|
| 1 | 0 | 0.00% |
| 2 | 38 | 6.91% |
| 3 | 147 | 26.73% |
| 4 | 130 | 23.64% |
| 5 | 57 | 10.36% |
| 6 | 49 | 8.91% |
| 7 | 30 | 5.45% |
| 8 | 48 | 8.73% |
| 9 | 40 | 7.27% |
| 10 | 11 | 2.00% |

Sum selected NFE=2,680 versus 10×550=5,500 for the **same oracle-visited control
cycles**: 51.27% reduction. The actual baseline visits 558 control states
(5,580 Action-DiT NFE), since different actions can change episode lengths.
Per-episode T, mean N*, sum N*, 10T and reduction are saved in `episode_compute.csv`.
Oracle evaluation actually runs every N (55 candidate NFE per state); its
overhead is intentionally excluded from the perfect-selector theoretical metric.
**No measured wall-clock speedup is claimed.**

## Alternative delta: offline labels only

| Delta | Mean N* | Median | P25/P75 |
|---:|---:|---:|---:|
| .005 | 8.016 | 8 | 8/9 |
| .01 | 4.873 | 4 | 3/6 |
| .02 | 3.105 | 2 | 2/3.75 |
| .04 | 1.675 | 1 | 1/2 |

All distributions and per-state labels are in `alternative_delta_summary.csv`
and `alternative_delta_offline.csv`. These describe only states visited by the
delta=.01 rollout. They do **not** measure closed-loop success at another delta;
changing delta changes future states and requires a new rollout. Any positive
delta can be recomputed from the stored raw errors; the selector uses configurable
`ORACLE_DYNAMIC_N.oracle_delta` and strict full-horizon RMSE < delta.

## Artifacts

Authoritative raw run: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7`.
Within each phase, `oracle_dynamic_n_audit/{fixed,oracle}/episodes/*.json` stores
candidate chunks and actions, errors, selected N, schedule metadata, observation
references/hashes, noise hash, seed, episode outcome and control-cycle indices.
`observations/*/*.npz` preserves the current images and proprioception.

An independent analysis copy is [here](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/REPORT.md):

- [Per-task/suite/global SR](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/closed_loop_success.csv)
- [Full/prefix/arm/gripper error curves](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/per_state_error_curves.csv)
- [Per-episode theoretical compute](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/episode_compute.csv)
- [N distribution](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/oracle_n_distribution.png)
- [Trajectory-wise N*](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/trajectory_nstar.png)
- [Aggregate error curve](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/aggregate_error_curve.png)
- [Representative state curves](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/representative_state_error_curves.png)
- [Alternative-delta distributions](../audit_runs/oracle_dynamic_n_20260915_v7/independent_analysis/alternative_delta_summary.csv)

## Requirement-by-requirement completion evidence

1. **Baseline/matching:** all 36 identities unique and matched; analyzer verifies
   initial-state hashes, seed, checkpoint, source, evaluation settings, horizon,
   and E. Baseline records contain only N=10, no oracle sweep.
2. **Proper candidates and same input:** each of 550 states has N=1..10 in order,
   all start at timestep 1000 and have N calls/negative full-span deltas.
   Frozen `run_proper_n_sweep` invokes independent samplers with identical
   `infer_kwargs`, no prior, start_sigma=1 and explicit reference noise.
   Frozen `infer_action` computes image/text/proprio/video conditioning before
   schedule construction; the denoiser gets latent, timestep and conditioning,
   not N or the remaining schedule. Initial latent is epsilon for all N.
   Schedules have exact float32 sigma endpoints; bf16 rounding of stored deltas
   is checked with 2e-3 tolerance, without modifying released sampling.
3. **Complete errors/chunks:** 5,500 raw candidate chunks; independent float64
   recomputation of full/prefix/arm/gripper metrics has max discrepancy 1.39e-17.
   N=10 candidate and reference agree exactly, all reference errors are zero.
   Full-horizon normalized RMSE matches Experiment C's metric.
4. **Oracle and true feedback:** each selected N is the first full RMSE < .01;
   stored selected normalized chunk equals that candidate exactly. Completion
   gate recomputes released denormalization and binary/inverted gripper, verifies
   executed prefixes exactly, and verifies sequential env steps. Frozen eval
   calls `env.step`, updates `obs`, and obtains a fresh model input at each replan.
5. **Future delta support:** raw curves, configurable delta, four offline label
   distributions, and explicit offline-versus-new-rollout limitation provided.
6. **Outcomes/compute:** per-task, per-suite, global SR; complete distribution,
   quantiles, trajectories, aggregate/representative curves; per-episode NFE and
   theoretical reduction all generated and inspected.
7. **Provenance/logging:** 1,108 observation files verified against hashes;
   seed 42 regenerates every initial-noise hash; outcomes and termination
   annotations agree with task results. All 136 frozen files match manifest
   SHA-256 hashes. No checkpoint update/training or predictor is in the run path.
8. **Terminal/verification:** ACP `SUCCEEDED`, 24 task result files, 72 complete
   episode records, both failure queues empty; independent summary byte-identical
   to worker summary; full suite 46 tests passed.

Reproduce verification from the project root:

```bash
MPLCONFIGDIR=/tmp/fastwam_audit_mpl python experiments/libero/analyze_oracle_dynamic_n_audit.py \
  --baseline /data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10 \
  --oracle /data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/oracle_delta_001 \
  --output /tmp/fastwam_oracle_independent_analysis
python experiments/libero/verify_oracle_dynamic_n_completion.py \
  --root /data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7
python -m pytest tests -q
```

Decision: observed Outcome A at the global level, with the task-level caveat
above. Report this mechanism result before introducing a practical N selector.
No predictor, sigma-start adaptation, looser-threshold closed-loop experiment,
or new training has been started as part of this audit.
