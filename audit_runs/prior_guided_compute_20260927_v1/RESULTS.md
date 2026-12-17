# LIBERO prior-guided compute sweep

**Single-scalar compute allocation: PARTIAL.**

The frozen signal ranks required compute meaningfully across most tasks, but it
does not yet establish a task-independent compute allocator. At the primary
delta=0.01, pooled Spearman rho is **0.481**, task-demeaned rho **0.430**, and
26/28 tasks have positive within-task rho. Oracle mean N* is **6.144**, implying
**38.56% ideal Action-DiT NFE reduction**. This is an offline oracle bound, not
measured acceleration or evidence of preserved closed-loop success.

## Setting and implementation

Reuse 772 prior-bearing control states from 28 tasks, four LIBERO suites and
84 episodes (three initial states/task); all three failed episodes are retained.
These tasks were held out from signal selection, not necessarily policy training.
H32 / E16 / baseline N10; checkpoint, original preprocessing and CPU action-noise
seed42 are unchanged. Fixed zero-based l19 / V / relative-L2 signal is the mean
of four scalar future-real distances (future seeds71–74, current seed71).
No feature/sign reselection, classifier, environment rerun or adaptive policy.

At each current state, p=previous full-policy action[16:32]. For every N=1,...,10,
u=N/10 and x[:16]=(1-u)*p+u*epsilon[:16], while x[16:32]=epsilon[16:32] **unscaled**.
An opt-in position mask in [FastWAM.infer_action](frozen_v1/source_v1/src/fastwam/models/wan22/fastwam.py)
implements this; its default inference path is unchanged. Float32 initialization
is cast to BF16. The unpaired half deliberately starts at full noise despite the
common candidate timestep u<1; this follows the requested initialization.

Each candidate independently runs exactly N Action-DiT calls, using shift5 from
actual sigma=N/10 to0. N10 uses the original pure-noise branch and is the fresh
same-sweep reference, not an archived action. [sweep.py](frozen_v1/sweep.py) records
actual calls, first network inputs and timesteps; this is **not prefix truncation**.
Observation, instruction, proprioception and epsilon are shared. First network
inputs/timesteps intentionally differ across N because u differs. Candidates use
the original current-only video prefill; existing fixed signal values are reused.

Error is float32 normalized seven-dimensional RMSE(A_N[:16], A_10[:16]). N* is
the earliest N for which **every subsequent candidate** also has error strictly
below delta. Task demeaning subtracts raw within-task means before ranking.

## Oracle results

| Delta | Mean N* | Median N* | Ideal NFE reduction | Pooled rho | Task-demeaned rho | Positive / negative tasks |
|---|---:|---:|---:|---:|---:|---:|
| **0.01** | **6.144** | **6** | **38.56%** | **0.481** | **0.430** | **26 / 2** |
| 0.005 | 8.953 | 9 | 10.47% | 0.465 | 0.397 | 25 / 3 |
| 0.02 | 3.867 | 3 | 61.33% | 0.480 | 0.472 | 25 / 3 |
| 0.04 | 2.490 | 1 | 75.10% | 0.496 | 0.463 | 26 / 2 |

All 28 task correlations are defined and nonzero at each threshold. Reduction is
1-mean(N*)/10; it excludes signal computation, prefill and other overhead.

| Delta | Counts at N*=1,2,3,4,5,6,7,8,9,10 |
|---|---|
| 0.01 | 0, 5, 49, 115, 138, 152, 125, 90, 51, 47 |
| 0.005 | 0, 0, 0, 0, 2, 13, 29, 150, 359, 219 |
| 0.02 | 116, 87, 213, 120, 70, 69, 29, 26, 19, 23 |
| 0.04 | 480, 37, 42, 55, 65, 33, 19, 13, 18, 10 |

## N=1..10 error curves

| N | Mean RMSE | Median RMSE | P90 RMSE |
|---|---:|---:|---:|
| 1 | 0.102905 | 0.031837 | 0.280026 |
| 2 | 0.097064 | 0.027207 | 0.277356 |
| 3 | 0.084982 | 0.018747 | 0.269715 |
| 4 | 0.061542 | 0.013530 | 0.195633 |
| 5 | 0.036179 | 0.011142 | 0.179752 |
| 6 | 0.023130 | 0.009191 | 0.023994 |
| 7 | 0.015796 | 0.007494 | 0.018411 |
| 8 | 0.011089 | 0.005921 | 0.011950 |
| 9 | 0.006031 | 0.004209 | 0.007813 |
| 10 | 0 | 0 | 0 |

All 772 individual curves and all four oracle labels are in
[error_curves.csv](verified_analysis_v1/error_curves.csv). N10 error is zero by
definition. Decreasing aggregate error does not mean every state is monotonic.

## Signal bins and task dependence — delta=0.01

Pooled signal-only quintile boundaries were fixed before candidate results.
Each histogram lists counts for N*=1 through10.

| Signal bin (actual min–max) | States | N* histogram | Mean N* | Median N* |
|---|---:|---|---:|---:|
| 0.92750–1.02371 | 155 | 0,3,28,42,38,24,11,8,0,1 | 4.794 | 5 |
| 1.02401–1.06132 | 154 | 0,1,10,34,33,30,15,21,5,5 | 5.721 | 5 |
| 1.06142–1.09796 | 154 | 0,1,5,24,34,28,31,19,8,4 | 6.052 | 6 |
| 1.09838–1.14688 | 154 | 0,0,5,8,21,41,33,26,8,12 | 6.682 | 7 |
| 1.14715–1.39045 | 155 | 0,0,1,7,12,29,35,16,30,25 | 7.471 | 7 |

Within-task rho median is **0.474**, with Q1/Q3 **0.252/0.536**. Exceptions are
libero_goal/task6 (−0.027, 17 states) and libero_spatial/task5 (−0.569, 15 states).
Some positive associations are nearly zero; 26 positive signs do not imply
26 statistically significant effects. Every task and secondary threshold is
reported in [per_task.csv](verified_analysis_v1/per_task.csv).

Task dependence remains substantial within the same signal bins. Among task/bin
cells with at least three states, the max-minus-min task mean N* is
**3.43, 3.25, 4.30, 2.83 and 3.38 steps** across bins1–5. For example, within bin3
(fixed interval [1.06136,1.09822)), libero_10/task6 averages **4.7** (10 states),
while libero_object/task6 averages **9.0** (3 states). These small, unequal cells
share an interval, not identical signal values; this is descriptive heterogeneity,
not a causal task effect. All cells are in [task_bins.csv](verified_analysis_v1/task_bins.csv).

## Non-monotonicity

**283/772 curves (36.66%)** have an adjacent error increase, with **382** increases;
the counts are unchanged when requiring an increase greater than1e-6. Maximum
upward RMSE jump per curve: mean **0.000749**, median **0**, P95 **0.003697**,
maximum **0.038117**. At delta0.01, the conservative label differs from first-hit
in **8 states (1.04%)**, adding at most **4 steps** (mean0.0272 over all states).
Affected counts at delta0.005/0.02/0.04 are **0/17/8**, respectively.

## Runtime evidence and limits

Job `pt-6s9idvd9` succeeded on September27, 2026 at02:50:21 +08:00; elapsed
17m01s, zero retries, one NVIDIA H10080GB, torch2.7.1+cu128, BF16 compiled.
Measured cost is **772×55=42,460 Action-DiT calls**, plus30 warmup evaluations;
no additional compile graphs were recorded during measured sweeps. The oracle
itself costs5.5 times the N10 action-call budget per state; it is not a speedup.

For the first state, actual BF16 timesteps (sigma=t/1000) were:

- N2: `[200,108.5]`.
- N4: `[400,326,238,132]`.
- N10: `[1000,980,952,920,884,832,768,680,556,358]`.

The ideal grids end at sigma0 after the final update, not an extra forward at0.
Quantized runtime deltas need not sum to exactly -N/10; both are recorded in
[EXAMPLE_TRACE.json](verified_analysis_v1/EXAMPLE_TRACE.json).

Local review revalidated source/config/input hashes, all856 original plan files,
all772 candidate bundles and55-call traces. A separate implementation checked all
7,720 errors, 3,088 oracle labels, fixed signals, task/bin statistics and CSV values;
local and worker summaries agree. See [INDEPENDENT_REVIEW.json](INDEPENDENT_REVIEW.json).

**Interpretation:** useful evidence for ranking compute demand, but only partial
support for allocating compute from this scalar alone. No allocation rule was
trained or calibrated. Prior tails come from full-policy rollouts, not recursively
generated low-N plans; within-episode samples are dependent. These offline results
do not establish a safe universal threshold, online speedup or closed-loop SR.
