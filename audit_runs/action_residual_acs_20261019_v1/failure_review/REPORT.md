# Failure review

Both ACS jobs are FAILED:

| Job | Pool | Started (UTC+8) | Finished (UTC+8) |
|---|---|---|---|
| pt-84pfdu1l | computing-cluster-01e-02 | 2026-10-19 21:49:15 | 21:51:59 |
| pt-6wk39ufq | computing-cluster-01e | 2026-10-19 21:49:57 | 21:51:01 |

Both resolved commands invoke worker.sh a1 and therefore share the attempt,
worker log and compiler cache paths. The shared worker log contains a
FileExistsError for attempts/a1. This proves a duplicate-attempt startup failure;
individual attribution cannot be proven from the shared log alone.

One invocation created attempts/a1 and reached collect_calibration. CONFIG.yaml
was written, but no runtime_config.json, completed feature state, stage exit
receipt, or INCOMPLETE marker exists. The stage log is empty. The available
evidence does not establish OOM, eviction, CUDA failure or another exit cause.
The worker log shows successful H100/CUDA/cuDNN preflight and CPU tests.
CANDIDATE None / NO-GO under a /tmp synthetic directory is unit-test output,
not an ACS experiment result. There are zero completed calibration states and
no fitted schedules, measured latency, or action-error results.

Both attempts to retrieve isolated platform realtime logs failed with HTTP403:
error.logstream.token_invalid; Resource Pod Info Expired. The platform says to
use console offline logs. Requested pt-84pfdu1l exit reason/offline-log tail from
the user; this remains needed to resolve the first-started invocation's failure.

Prepared worker_unique.sh, an external recovery launcher preserving the sealed
experiment. It appends a fresh UUID to the attempt label on every invocation,
so console copies get independent attempt/log/cache directories. Validated two
same-label launches, forwarded arguments, unsafe label rejection and shell syntax
with a stub worker; no GPU job was launched. Original experiment/source hashes
remain unchanged. Evidence is in launcher_validation.json.

Future finite command after the unresolved failure is diagnosed:

timeout --signal=TERM --kill-after=60s 10800 bash /data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/worker_unique.sh recovery

No new job has been submitted during this failure review.
