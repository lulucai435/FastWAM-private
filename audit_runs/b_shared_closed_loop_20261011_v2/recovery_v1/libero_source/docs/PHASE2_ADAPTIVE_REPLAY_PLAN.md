# Phase 2 Offline Adaptive Integration Replay

This implementation reuses the 72 frozen Phase-1 planning states and performs exactly
one complete adaptive action-flow integration per state. It never resets or steps a
LIBERO environment.

## Frozen protocol

- `atol=0.001`, `rtol=0.01`, `rho_max=4.0` for every task and suite.
- The first step is the actual first interval of the released shifted proper-10 schedule.
- Every later step is the largest estimated-safe step in the interval connected to
  `q=0`, bounded by the remaining sigma and `4*q_prev`.
- Candidate search is arithmetic on cached states and velocities and has zero Action-DiT
  calls. A 257-point monotonicity sanity grid is evaluated at every step. If a
  non-monotonic curve is observed, the first unsafe crossing terminates the trusted
  interval and a bracketed bisection refines that boundary.
- The solver terminates only when the normal error criterion accepts the remaining
  interval to sigma zero. There is no separate jump heuristic.
- Every velocity after bootstrap is evaluated on the newly generated adaptive state.

## Audit separation

The complete adaptive path is frozen before any dense reference is computed. All local
steps plus the full endpoint reference are then batched into independent 50/100/200-step
Euler integrations. These reference calls are excluded from adaptive NFE and cannot
change any controller decision.

Fixed-10 is independently replayed from the same Gaussian noise and conditioning. The
output reports adaptive endpoint error against the dense reference and Fixed-10, but
does not claim task-success preservation or wall-clock speedup.

## Gates

The cluster runner verifies immutable source and all external input hashes, confirms the
live GPU and CUDA runtime, runs one state from each of four suites, rejects pathological
NFE or projected runtime, collects all 72 states, produces the requested CSV files and
six plots, and independently replays all numerical invariants before writing
`VERIFICATION.json`.

No training, N-star, d29, environment execution, task-specific tuning, safety calibration,
or learned confidence model is present.
