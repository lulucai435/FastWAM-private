# Fast-WAM Oracle Dynamic-N Closed-Loop Audit

## Primary closed-loop result

| Method | Successes | Episodes | Success rate |
|---|---:|---:|---:|
| Fixed N=10 | 35 | 36 | 0.9722 |
| Oracle N*, delta=.01 | 35 | 36 | 0.9722 |

Per-task and per-suite rows are in `closed_loop_success.csv`.

## Selected N and theoretical compute

States=550; mean=4.873; median=4.000; P25/P75=3.000/6.000; min/max=2/10.

Theoretical Action-DiT NFE reduction: 51.27%.

The oracle sweep overhead is excluded; this is not a wall-clock speedup claim.

## Artifacts

- `per_state_error_curves.csv`: independently recomputed full/prefix/arm/gripper errors for all N=1..10.
- `alternative_delta_offline.csv` and `alternative_delta_summary.csv`: labels/distributions at .005/.01/.02/.04 for states visited by the delta=.01 rollout only.
- `episode_compute.csv`: trajectory-wise selected NFE and theoretical reduction.
- `oracle_n_distribution.png`, `trajectory_nstar.png`, `aggregate_error_curve.png`, `representative_state_error_curves.png`.

Alternative-delta labels are descriptive only; closed-loop success at another delta requires a new rollout.
