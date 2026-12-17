# Pending authorization: one finite replay-diagnosis job

The user asked to locate the failure. Offline investigation and diagnostic
instrumentation are prepared. The earlier recovery authorization covered only
`pt-gfoemmuj`; it is not reused for this distinct diagnostic GPU submission.

| Setting | Proposed exact target |
|---|---|
| Job display name | `fastwam-kv-replay-diagnosis-0925-v1` |
| Profile / workspace | `loop` / `share-space-01e` |
| Pool | `computing-cluster-01e` (display `computing_cluster_01e`) |
| Worker / GPU | One worker, one GPU, `N6lS.Iu.I10.1` |
| Quota / priority | SPOT / NORMAL |
| Time bound | 3600 s, then 30 s kill grace |
| Retries | Zero; no automatic resubmission |
| Image | `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506` |
| AFS ID | `01995896-d54c-7816-90b3-0ce73bce9936` |
| Mounts | `/L202500128` → `/data`; `/share-folder` → `/share` |
| Command | `bash /data/code/FastWAM/audit_runs/kv_replay_diagnosis_20260925_v1/frozen_v1/run.sh` |
| Output | `/data/ckpt/FastWAM/audits/20260925_kv_replay_diagnosis_v1` |

Four sequential fresh processes on the SAME allocation, not four GPUs. Two
existing frozen states only. Total planned cost: 44 joint prefills and 560
Action-DiT NFE, including warmups and cached-action controls. Stop after the
finite diagnostic; no environment rerun, training, extra episodes, recovery
merge, production change or threshold relaxation. Preserve every prior artifact.

Machine-readable target and frozen hashes: `SUBMISSION_PLAN.json`
(`authorized=false`). Settings derive from the verified prior allocation and
must be rechecked along with duplicate jobs before creating this attempt.
