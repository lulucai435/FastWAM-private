# Replacement attempt authorization

On 2026-09-23 the user replied "提交" to the explicit proposal for one replacement
Video-KV audit job: computing-cluster-01e, one N6lS.Iu.I10.1 GPU worker, SPOT,
NORMAL priority, at most 14400 runtime seconds, zero automatic retries.
This replaces failed job pt-joq26xm5; it does not authorize further retries.

The scientific code remains the unchanged frozen_v1 harness under
video_kv_reuse_20260923_v1, manifest
e1390db8bce2c126cd95f17db4dce8f9b6e5f7e918c019d363777a93f8202125.
The existing interpretation authorization remains applicable.

Changes are limited to a distinct v2 launcher/output/log, strict original-path
preflight, and adding the missing /share mount. No dataset copying or scientific
parameter changes. The historical fallback mapping in the frozen code is not
used: preflight requires every original source path to exist and match its hash.

Both mounts use PV_AFS 01995896-d54c-7816-90b3-0ce73bce9936 in cn-sh-01e:

- /L202500128 -> /data
- /share-folder -> /share

These subdirectories were verified from current CCI app-0tan0svc, UID
376e4b322d184716bed9fe44bc7adf05. They are not aliases of each other.

Output: /data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v2.
Command: bash /data/code/FastWAM/audit_runs/video_kv_reuse_20260923_v2/run.sh.
