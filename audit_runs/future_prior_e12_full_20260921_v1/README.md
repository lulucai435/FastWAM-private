# Experiment C0: Formal E12 Audit — Completed

Job `pt-46sjutwc` was submitted on 2026-09-21 at 15:59:05 +08:00.
Its resolved configuration matches the authorized target: original pool,
one SPOT GPU, four-hour execution cap, zero automatic retries, and the
unchanged frozen source from the completed C0 pilot.

The job succeeded at 17:16:53 +08:00, after 48m06s of runtime with zero retries.
All 36 episodes completed: 35 successes (97.22%), 472 plans, 436 transitions.
The released-weight decoder gate and full independent numerical recheck passed;
all 12 plots were visually inspected. See the [reviewed English report](RESULTS.md)
and [numerical evidence](NUMERICAL_RECHECK.json).

Conclusion: modest, seed-stable, pairing-sensitive causal reliability information
is available at E12, with important task heterogeneity. This is not proof of safe
tail reuse or speedup. The next separately authorized stage is actual
reuse/light refinement/full regeneration, not another dynamic-N or residual-only audit.

Scope: four suites, tasks 0/1/2 in each suite, fixed initial states 0/1/2;
36 episodes. Retain failures; do not replace them or pool pilot observations.
The policy remains H32/N10/shift5, with E12 execution and observational probes.
No adaptive prior/sigma/N or action intervention is enabled.

See [submission and current verified state](submission.json),
[exact target and command](PLANNED_SUBMISSION.json),
[authorization](AUTHORIZATION.md), and
[pilot review](../future_prior_e12_pilot_20260921_v1/RESULTS.md).

Output: `/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1`.
The final completion checklist is in [COMPLETION_AUDIT.json](COMPLETION_AUDIT.json).
Experiment B artifacts and the frozen worker outputs were left unchanged.
