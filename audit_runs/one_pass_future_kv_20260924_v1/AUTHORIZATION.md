# Submission authorization

On 2026-09-24 the user replied “授权” to the explicit request to submit this
one-pass future-KV audit on `computing-cluster-01e`, one SPOT GPU using
`N6lS.Iu.I10.1`, with `/data` and `/share` mounted, at most one hour of worker
execution (30-second termination grace), zero automatic retries, four frozen
states, and no rollout.

This authorizes one submission matching `PLANNED_SUBMISSION.json`. It does not
authorize duplicate jobs, retries, changing other jobs, or expanding the audit.
Frozen source content SHA256:
`ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
