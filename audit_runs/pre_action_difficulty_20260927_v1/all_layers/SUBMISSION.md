# Authorized all-layer current-V prefill-only audit

User authorization: “OK,我知道了,可以提交，授权”. One new attempt, no automatic retries.

- Profile loop; workspace share-space-01e; pool computing-cluster-01e.
- One N6lS.Iu.I10.1 worker requesting one GPU; SPOT / NORMAL.
- Display name fastwam-preaction-layers-0927-v1.
- Image registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506.
- AFS 01995896-d54c-7816-90b3-0ce73bce9936, cn-sh-01e:
  /L202500128 -> /data and /share-folder -> /share.
- Two-hour worker timeout; zero fault-tolerance/anomaly retries.
- Output /data/ckpt/FastWAM/audits/20260927_preaction_layers_v1.
- Three warmup + 772 measured Video prefills; expected Action-DiT NFE **zero**.
- No environment steps, training, new oracle labels, or allocator deployment.
- Archive all30 current-V layers (~14 GB); retain archived l19 for primary features.

The same account's successful pt-6s9idvd9 was described immediately before
preparation to verify image, pool, one-GPU request and both mounts. No quota API
was available; single-GPU admission and actual worker hardware must be verified
on this attempt. Inspected installed create help. Duplicate-name check returned
no jobs. Both working and frozen CPU contract tests must pass before submission.
Training/backward/distributed gates are inapplicable to this single-GPU inference
audit. Three guarded warmup prefills are the runtime forward/storage preflight.

Command: `bash /data/code/FastWAM/audit_runs/pre_action_difficulty_20260927_v1/all_layers/frozen_v1/run.sh`.
Source and harness hashes are pinned by frozen_v1/RUN_PLAN.json and FROZEN_RECORD.json.
submit_once.py records the one create attempt and verifies the resolved resource,
owner, image, command, mount and retry settings. Submission is not audit completion.

Submitted job: **pt-z6sigu7w**, initial verified state **QUEUEING**.
JOB_SUBMITTED.json contains the resolved description; SUBMISSION_VERIFIED.json
records successful one-GPU, SPOT, zero-retry and both PV_AFS mount checks.
Actual worker hardware and runtime zero-NFE trace remain pending allocation.
