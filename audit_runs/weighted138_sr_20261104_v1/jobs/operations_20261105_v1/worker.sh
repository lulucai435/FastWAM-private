#!/usr/bin/env bash
set -euo pipefail
OPS_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1/jobs/operations_20261105_v1
ORIGINAL_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1
OPS_SHARD="${1:?shard required}"
OPS_NUMBER="${2:?attempt required}"
case "$OPS_SHARD:$OPS_NUMBER" in [012]:[123]) ;; *) exit 2 ;; esac
OPS_ATTEMPT="$OPS_ROOT/shard$OPS_SHARD/attempt$OPS_NUMBER"
OPS_WATCH_PID=
exec > >(tee "$OPS_ATTEMPT/wrapper.log") 2>&1

cleanup_watch() {
  OPS_WORKER_EXIT=$?
  trap - EXIT TERM INT
  printf '%s\n' "$OPS_WORKER_EXIT" > "$OPS_ATTEMPT/exit_code.txt"
  if [[ -n "$OPS_WATCH_PID" ]]; then
    kill -TERM "$OPS_WATCH_PID" 2>/dev/null || true
    wait "$OPS_WATCH_PID" 2>/dev/null || true
  fi
  /data/code/FastWAM/.venv/bin/python -B "$OPS_ROOT/operations.py" worker-finish \
    --attempt "$OPS_ATTEMPT" --exit-code "$OPS_WORKER_EXIT" || true
  exit "$OPS_WORKER_EXIT"
}
trap cleanup_watch EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
/data/code/FastWAM/.venv/bin/python -B "$OPS_ROOT/operations.py" worker-start --attempt "$OPS_ATTEMPT"
OPS_UUID="$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$OPS_ATTEMPT/telemetry"
OPS_TELEMETRY="$OPS_ATTEMPT/telemetry/$OPS_UUID.jsonl"
/data/code/FastWAM/.venv/bin/python -B -u \
  "$ORIGINAL_ROOT/jobs/0/recovery_20261104_v1/resource_watch.py" \
  --root-pid "$$" --output "$OPS_TELEMETRY" --interval 10 --max-seconds 21600 &
OPS_WATCH_PID=$!
printf 'OPERATIONS_RESOURCE_WATCH %s %s\n' "$OPS_WATCH_PID" "$OPS_TELEMETRY"
for ((OPS_WAIT=0; OPS_WAIT<10; OPS_WAIT++)); do
  [[ -s "$OPS_TELEMETRY" ]] && break
  kill -0 "$OPS_WATCH_PID" 2>/dev/null || exit 1
  sleep 1
done
[[ -s "$OPS_TELEMETRY" ]] || exit 1
bash "$ORIGINAL_ROOT/worker.sh" "$OPS_SHARD"
