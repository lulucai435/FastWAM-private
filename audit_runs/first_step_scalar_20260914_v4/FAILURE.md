# v4 preflight failure

- Job: `pt-siv38eom`
- Hardware/CUDA/source integrity gates: passed
- Frozen source content SHA-256: `bd84b14a6c3dd017e23efd41a0f44225763bc1d3d98bec9a4621c164e8d5d81f`
- The strict NFE10 replay gate (`RMSE <= 0.001`) passed for the first state.
- The captured hidden pooled vectors matched the API values exactly.
- Failure: 2 of 28 velocity-stat entries differed by at most `1.1920928955078125e-07` under a zero-tolerance assertion.

Root cause: Fast-WAM computes the velocity statistics on the GPU and then copies them to CPU. v4 copied the full velocity to CPU first and redundantly recomputed the statistics there, so normal reduction-order differences prevented bitwise equality. This is an audit self-check issue, not policy replay drift or feature drift. No feature artifact was committed.

Resolution: v5 computes and stores the audit-side velocity statistics from the same GPU velocity with the exact Fast-WAM formulas, then compares the two CPU copies bitwise. The Action graph, strict replay gate, and feature definitions are unchanged.
