#!/usr/bin/env bash
set -uo pipefail
RECOVERY_ROOT=/data/code/FastWAM/audit_runs/cache_repair_rollout_20261030_v2/jobs/2/recovery_20261031_v1
RECOVERY_PYTHON=/data/code/FastWAM/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec 9>"$RECOVERY_ROOT/RUN.lock"
flock -n 9 || exit 75
"$RECOVERY_PYTHON" "$RECOVERY_ROOT/guard.py" prepare || exit "$?"
recovery_finish() {
  RECOVERY_WORKER_EXIT=$?
  trap - EXIT
  "$RECOVERY_PYTHON" "$RECOVERY_ROOT/guard.py" finish --worker-exit-code "$RECOVERY_WORKER_EXIT"
  RECOVERY_GUARD_EXIT=$?
  if [[ "$RECOVERY_GUARD_EXIT" != 0 ]]; then exit "$RECOVERY_GUARD_EXIT"; fi
  exit "$RECOVERY_WORKER_EXIT"
}
trap recovery_finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
bash /data/code/FastWAM/audit_runs/cache_repair_rollout_20261030_v2/worker.sh 2
exit "$?"
