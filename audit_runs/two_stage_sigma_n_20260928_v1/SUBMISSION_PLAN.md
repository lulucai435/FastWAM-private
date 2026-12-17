# Phase A resource plan — authorized and submitted

Update 2026-09-28: the user explicitly authorized Phase A with "授权提交".
Submitted once as pt-su5qdf1o; initial state CREATING. Resolved resources, command,
image, zero retries and both AFS mounts passed verification. All 25 frozen CPU
tests passed. See FROZEN_RECORD.json, FROZEN_CPU_TESTS.json, JOB_SUBMITTED.json and
SUBMISSION_VERIFIED.json. Phase B and retries remain excluded.
The proposal below is retained as the pre-authorization record, not current status.

This is a new audit, not covered by authorization for completed pt-z6sigu7w.
Only Phase A is proposed now. No GPU has been started; prepared_v1/RUN_PLAN.json
has gpu_authorized=false and the launcher/collector refuse to run it on a worker.

- Profile: loop; workspace: share-space-01e.
- Proposed display name: fastwam-two-stage-sigma-a-0928-v1.
- Pool: computing-cluster-01e (display computing_cluster_01e).
- One N6lS.Iu.I10.1 worker, requesting one GPU; SPOT / NORMAL.
- Zero retries, fault tolerance/anomaly retry disabled; two-hour worker timeout.
- Image: registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506.
- AFS01995896-d54c-7816-90b3-0ce73bce9936, cn-sh-01e:
  /L202500128 → /data and /share-folder → /share.
- Unique output: /data/ckpt/FastWAM/audits/20260928_two_stage_sigma_a_v1.
- Measured Action-DiT cost: 772×10 positive sigmas×10 steps=77,200 NFE.
  Standard warmup:30 NFE. Total77,230; no direct-reuse NFE and no extra reference run.
- No environment rollout, Phase B job, final allocator or closed-loop in this attempt.

Read-only pt-z6sigu7w description reconfirmed the same account, pool, image, one-GPU
specification and both PV_AFS mounts. Hardware is not inferred from the SKU name;
the worker will print nvidia-smi and PyTorch hardware. No current quota API is
available; scheduler admission must confirm the requested single-GPU capacity.

After fresh explicit authorization: inspect installed create help and deduplicate;
create frozen_v1 with authorized=true and a recorded authorization quote; rerun
frozen checks; submit exactly one job; describe and verify command, mounts and
retry/resource settings. Do not mutate the prepared snapshot into an implicitly
authorized job or auto-resubmit a failed attempt.

Proposed worker command:
`bash /data/code/FastWAM/audit_runs/two_stage_sigma_n_20260928_v1/frozen_v1/run_a.sh`.

After Phase A, review its results, freeze all28 task-held-out g mappings, enumerate
the required(state,sigma) Phase B pairs, and present Phase B cost/authorization
separately. Completing Phase A does not complete the full two-stage objective.
