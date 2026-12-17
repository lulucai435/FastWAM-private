# Phase 3 Closed-Loop Adaptive Integration Protocol

## Matched evaluation

Phase 3 reuses the existing Fixed-10 baseline at
`/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10` and runs the
unchanged Phase-2 controller on the same 12 LIBERO tasks and three initial-state
indices per task. Both methods use seed 42, the released checkpoint, action horizon
32, execute 10 actions per planning call, wait 30 initial simulator steps, and use
the same suite-specific timeout.

The adaptive controller remains fixed at `atol=0.001`, `rtol=0.01`, and
`rho_max=4.0`. Every planning call starts from sigma 1, uses the actual first
interval of the proper Fixed-10 schedule as bootstrap, and terminates at sigma 0.
It uses no dense reference, N-star, d29, learned component, calibration, or RL.

## Predeclared interpretation

The controller is worth continuing only if all four conditions hold:

1. Adaptive loses at most one successful episode relative to Fixed-10 among the 36
   matched episodes.
2. Adaptive mean Action-DiT NFE per planning call is at most 8 (at least 20% below
   Fixed-10).
3. Adaptive mean replanning calls per episode is no more than 10% above Fixed-10.
4. Adaptive mean total Action-DiT NFE per episode is strictly below Fixed-10.

These gates are frozen before the Phase-3 run and do not tune or calibrate the
controller. The experiment makes no numerical local-error calibration claim.
