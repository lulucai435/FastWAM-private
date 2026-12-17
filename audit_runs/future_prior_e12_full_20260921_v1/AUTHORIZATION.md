# Full C0 Submission Authorization

On 2026-09-21 the assistant requested authorization for the formal 36-episode
E12 audit in computing-cluster-01e-02, using one SPOT GPU, a four-hour execution
cap, zero automatic retries, and the same frozen code as the reviewed pilot.
The user explicitly replied: "提交" (submit).

This authorizes one full attempt with the exact target in PLANNED_SUBMISSION.json.
The later request to compact context did not revoke authorization. No repeated
approval is required for this attempt. It does not authorize extra GPUs, another
pool, reserved quota, retries, replacement episodes, or policy interventions.

Source content SHA256:
`c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`.

Passed pilot: `pt-331r10iv`. The pilot establishes implementation readiness,
not a stable scientific signal. Its episode is excluded from formal statistics.

Output: `/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1`.
