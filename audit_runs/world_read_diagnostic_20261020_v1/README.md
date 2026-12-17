# Fixed-world read mechanism diagnostic

Question: does repeated world reading have a different refresh requirement from
action refinement within one FastWAM denoising trajectory?

This is a mechanism study, not a deployable accelerator. It uses the exact frozen
BF16 source, checkpoint, H32/N10/sigma-shift-5 configuration and hashed inputs of
`../action_residual_acs_20261019_v1`. That experiment and production code are untouched.

## Design

- 36 discovery states: 12 RoboTwin tasks × one episode × early/middle/late.
- 36 held-out episode states: the same tasks, a second episode, the same phases.
- These are historical research inputs. No claim of unseen-task or pristine test generalization.
- Single-point grid: steps 3, 6, 9 × layers 4, 14, 24, zero-based, on one predeclared
  discovery state per task (four early, four middle, four late). Five interventions
  per site, 540 single-point trajectories.
- Combined tests: fixed50 and previously fitted Global50 schedules, five
  interventions on all 72 states, 720 trajectories. The first step is always fresh.
- Cache anchors are the last actual refresh of that layer. Cache resets per call.
- Trace video/action normalized reads, their weighted contributions, allocation
  alpha, query, full residual, FFN gated residual, attention entropy and time gates.
  Save every historical anchor/target pair matrix and per-head read statistics.
- Frozen schedules and site selection; no schedule/predictor fitting in this study.

## Five interventions

1. `video_fresh_alpha`: old normalized video read, fresh attention allocation and
   fresh action read. Oracle diagnostic because video scores still get computed.
2. `video_partition`: old video read and old video log partition; combine with
   fresh action read/log partition to obtain the new mixed weight.
3. `action_fresh_alpha`: old action read with fresh allocation and video read.
4. `attention`: old entire mixed attention output, current projections/gates/FFN.
5. `layer`: old entire layer residual, matching the previous whole-layer baseline.

For attention variants, the diagnostic adds `replacement - current_reference`
to the native BF16 attention output before projection. This isolates intervention
effects from changing the attention kernel. The diagnostic computes extra work:
its runtime is not the speed of a cache implementation. Equal site counts also
do not imply equal FLOPs or latency. Whole-layer and attention-only comparisons
are interpreted with their differing scope explicitly stated.

The normalized reads and mixing weights are derived from FP32 logits with masks
and log-sum-exp normalization. Native computations are used unmodified for traces.

## Gates and output

CPU tests compare the decomposition to independent SDPA with boolean/additive
masks, empty branches/rows, and verify partition reuse and no-op preservation.
GPU preflight requires the prior H100/BF16/cuDNN environment. Each state requires:
an exactly identical observational/native final action; bounded reference
reconstruction error; deterministic repeated cache calls; and unchanged native
output after interventions. A failed check stops the study.

Each complete state writes a checksum receipt and can be imported into a unique
recovery attempt using `worker.sh --resume-from /absolute/attempt/path`.
Partial states are never imported. Worker attempts/logs use UUIDs.

The generated report contains pooled drift and intervention RMSE, with raw
per-state/per-layer/per-head evidence available for follow-up analysis. It does
not claim SR, training-free deployment, latency improvement, or a confirmed
novel mechanism.

Run `prepare.py` once after local checks to seal the scripts and dependencies.
The authorized submission is one spot worker in `computing-cluster-01e-02`,
1 GPU / 8 CPUs / 128 GiB, 3-hour timeout, no automatic retries.
