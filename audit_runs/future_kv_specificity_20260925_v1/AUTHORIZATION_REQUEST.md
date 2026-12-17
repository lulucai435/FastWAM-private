# Pending authorization: frozen initial-current recovery

No new GPU job has been submitted. Earlier authorization for `pt-c4qgw3xw` is not
treated as approval for this new job.

The full specificity audit needs 36 missing initial current KV caches. Replay
these frozen observations, plus 12 existing-state equality controls (one/task).
No environment rerun, classifier training, or additional episodes.

| Item | Exact proposed target |
|---|---|
| Profile / workspace | `loop` / `share-space-01e` |
| Pool | `computing-cluster-01e` (display: `computing_cluster_01e`) |
| Display name | `fastwam-future-kv-specificity-recovery-0925-v1` |
| Resource | 1 worker, 1 GPU, spec `N6lS.Iu.I10.1` |
| Quota / retries | SPOT, NORMAL priority, zero automatic retries |
| Bound | 3600 s launcher limit; 30 s kill grace |
| Inference | 48 measured joint prefills / 480 Action-DiT NFE; 3 warmups / 30 NFE |
| Image | `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506` |
| AFS volume | `01995896-d54c-7816-90b3-0ce73bce9936` |
| Mounts | `/L202500128` → `/data`; `/share-folder` → `/share` |
| Command | `bash /data/code/FastWAM/audit_runs/future_kv_specificity_20260925_v1/frozen_v1/run_recovery.sh` |
| Output | `/data/ckpt/FastWAM/audits/20260925_future_kv_specificity_recovery_v1` |

The source snapshot and checkpoint match the previous successful audit. Resource
settings come from that job's verified submission and will be rechecked before
create. Actual hardware is checked on the worker, not inferred from spec name.
Exact replay controls must pass before missing caches can be merged. No retries,
pool changes, environment reruns or larger run are covered by this request.

The machine-readable settings and frozen hashes are in `SUBMISSION_PLAN.json`.
