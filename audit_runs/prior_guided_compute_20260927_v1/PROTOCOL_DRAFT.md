# Prior-guided compute sweep — protocol draft

## Scope and reuse

Use the completed feature-selection-held-out cohort: task IDs 3–9 in each of
libero_10, libero_goal, libero_object and libero_spatial, initial states 0/1/2.
Reuse all 772 adjacent E16 planning-state pairs from 84 episodes (856 plans),
including failed episodes. There are no new environments, rollouts, classifiers,
feature searches, adaptive policies, or label-dependent state selections.

Reuse the verified l19 (zero-based) / V / relative-L2 scores: the mean of four
scalar future-to-current distances with future seeds 71–74 and current seed 71.
Score direction remains larger distance = expected larger compute need. Treat
all original feature choices as frozen. This is an offline oracle audit, not
evidence of closed-loop success or wall-clock acceleration.

## Candidate contract

H32 / E16, released checkpoint/preprocessing, normalized seven-dimensional
actions, action noise seed 42 on CPU, BF16 compiled, original precision policy.
At a current state t, use only the previous collected plan's normalized tail
`p = previous_action[16:32]`. This is the old full-policy tail, not a teacher
chunk from a new candidate and not a recursively generated low-N policy tail.

For N = 1,...,10, set u = N/10. Use the same Gaussian epsilon, observation,
instruction and proprioception across candidates. Initialize exactly:

- x[0:16] = (1-u) * p + u * epsilon[0:16].
- x[16:32] = epsilon[16:32], unscaled and without a prior.

The existing whole-chunk prior interpolation does NOT implement the second
equation when the missing tail is filled with zero; it would produce u*epsilon.
Use an explicit prior mask (first16 positions only), preserving default inference
when this opt-in mask is absent. Record pre-cast float32 and actual BF16 input
semantics, actual timesteps/deltas and observed Action-DiT call counts.

Every candidate is a separate sampler run with exactly N refinement calls.
No prefix truncation, shared integration trajectory, early exit or monotonicity
assumption. N10 is pure noise and is the fresh reference computed in the same
sweep; no old archived output is used as the oracle target or equality gate.

This differs from the earlier pure-noise proper-N audit: the Gaussian epsilon
is shared, but the first network latent and timestep are intentionally N-dependent
here because both prior mixing and actual start_sigma depend on N/10. Do not
require the first Action-DiT forward to be identical across these candidates.
`sweep.py` verifies each first input against its own prescribed initialization
after the actual dtype cast, and observes N calls independently of self-reported
sampling metadata. It records ideal sigma nodes separately from quantized runtime
timesteps/deltas; their BF16 delta sum need not equal exactly -N/10.

### Schedule decision — awaiting user clarification

Recommended: interpret u as the actual starting sigma, preserve the existing
shift=5 schedule constructor, and independently integrate sigma=u to0 in N steps.
This makes N10 identical in initialization/schedule to the existing fresh N10
baseline. It is NOT a constant 0.1 delta-sigma grid. Alternative requested for
clarification: a linear sigma grid u to0, which would also alter the N10 schedule.
Do not freeze or submit an inference implementation until this choice is resolved.

The unpaired last16 positions deliberately start as full noise even at u<1,
while the network receives the common candidate timestep. Preserve this explicit
user-specified asymmetry; do not silently rescale or zero-fill that noise.

## Oracle and fixed analysis

For each state and candidate, compute float32 normalized-action
`e(N) = sqrt(mean((A_N[:16] - A_10[:16])**2))`, all seven action dimensions.
Require e(10)=0. For delta 0.01 (primary) and 0.005/0.02/0.04 (secondary), use
the earliest N whose entire suffix N,...,10 is strictly below delta. Never use
first threshold crossing in place of this conservative suffix criterion.

For every delta report full N* distribution, mean/median, theoretical Action-DiT
NFE reduction `1 - mean(N*)/10`, pooled and raw task-demeaned Spearman rho,
every task's rho and positive/negative/zero/undefined counts. Undefined constant
N* tasks remain visible. No per-task sign changes or exclusion of weak tasks.

Use five pooled signal-quantile bins, with edges determined from signal only,
not errors or N*. Keep identical edges across all delta values and tasks;
do not split equal scores across bins. Report each bin's N* distribution and
within-bin per-task counts/mean/median. Show variation among task cells with at
least three states, alongside all raw cells; do not imply a small cell is precise.

Non-monotonicity: count strict adjacent increases e(N+1)>e(N), and separately
increases greater than a fixed 1e-6 numerical reporting tolerance. Report fraction
of affected curves, counts of increases, maximum upward-jump mean/median/p95/max,
and the difference between conservative N* and naive first-hit N* per delta.
Keep all 10 errors per state. Publish the per-N aggregate curve and all raw curves.

Report task dependence as descriptive, including whether comparable pooled
signal ranges correspond to widely varying task-level N*. Do not train or deploy
a compute allocator. Final verdict: Single-scalar compute allocation:
PROMISING / PARTIAL / WEAK, with actual effect sizes and exceptions; no tuned
numeric verdict cutoff or causal/safety claim.

## Cost and completion

One measured oracle sweep costs 1+...+10=55 Action-DiT calls per state, hence
42,460 calls for 772 states, before declared warmups/verification calls. Report
actual measured and total counts separately. The oracle sweep itself is not
a speedup; the N* reduction is an idealized action-network-only allocation bound,
excluding signal, video prefill and other overhead.

Final English report must cover prior injection, all N=1..10 error curves,
all four oracle thresholds, signal/N* association, task dependence,
non-monotonicity and the verdict. New GPU authorization is required before any
submission. Prior audit source/outputs remain immutable.
