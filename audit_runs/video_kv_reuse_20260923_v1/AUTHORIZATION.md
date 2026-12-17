# GPU resource authorization

On 2026-09-23 the user replied “授权” immediately after being shown the exact
PLANNED_SUBMISSION.json target: one Video-KV audit job in computing_cluster_01e,
single GPU SPOT, specification N6lS.Iu.I10.1, at most four worker-runtime hours,
zero automatic retries, 522 offline transitions under two fixed samplers and no
new environment rollout.

Authorized command:
`bash /data/code/FastWAM/audit_runs/video_kv_reuse_20260923_v1/frozen_v1/run.sh`

The 13-file frozen harness manifest is
`e1390db8bce2c126cd95f17db4dce8f9b6e5f7e918c019d363777a93f8202125`.
All frozen hashes were rechecked immediately before submission; no existing
matching cluster job, local submission record or target output directory existed.
Pool capacity inspection reported 32 idle SPOT GPUs, not a reservation.

The explicit earlier interpretation authorization remains in force. This resource
authorization covers exactly one attempt, not an automatic replacement, scope
expansion, additional rollout or another sampler.
