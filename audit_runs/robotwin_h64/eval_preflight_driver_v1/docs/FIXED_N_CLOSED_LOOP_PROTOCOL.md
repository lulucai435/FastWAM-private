# Fixed-N Closed-Loop LIBERO Baselines

This experiment compares proper full-span Fixed-5, Fixed-6, and Fixed-7
samplers with the matched Phase-3 Fixed-10 and Adaptive results. It uses the
same 36 episode identities (12 tasks, three initial states, four suites), seed
42, checkpoint, 32-action horizon, 10-action execution horizon, 30-step reset
wait, and suite-specific timeout rules.

Each fixed method calls `model.infer_action` once per planning event with
`num_inference_steps=N`. Sampling metadata is retained and the completion gate
requires exactly N timesteps and N negative deltas, a start at sigma 1, and a
reconstructed endpoint at sigma 0. No N=10 prefix is used.

The Adaptive-versus-compute-matched verdict is fixed before outcomes are read:
the closest fixed method minimizes absolute mean NFE/planning distance, and
one method dominates only when its success rate is no worse and its mean total
NFE/episode is no worse, with at least one strict improvement. Otherwise the
result is reported as no clear Pareto dominance. No settings are tuned after
observing outcomes.

The finite ACP runner performs one full episode for each N as a preflight,
validates its schedule, then evaluates all 36 episodes for each N. Final
analysis and an independent raw-artifact verifier must both finish before the
completion marker is printed.
