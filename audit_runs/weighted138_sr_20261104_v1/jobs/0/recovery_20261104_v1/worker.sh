#!/usr/bin/env bash
set -euo pipefail
RECOVERY_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1/jobs/0/recovery_20261104_v1
ORIGINAL_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1
/data/code/FastWAM/.venv/bin/python -B "$RECOVERY_ROOT/recover.py" check
RECOVERY_ATTEMPT="$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$RECOVERY_ROOT/telemetry"
RECOVERY_TELEMETRY="$RECOVERY_ROOT/telemetry/$RECOVERY_ATTEMPT.jsonl"
RECOVERY_WATCH_PID=

cleanup_watch() {
  RECOVERY_WORKER_EXIT=$?
  trap - EXIT TERM INT
  if [[ -n "$RECOVERY_WATCH_PID" ]]; then
    kill -TERM "$RECOVERY_WATCH_PID" 2>/dev/null || true
    wait "$RECOVERY_WATCH_PID" 2>/dev/null || true
  fi
  exit "$RECOVERY_WORKER_EXIT"
}
trap cleanup_watch EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

/data/code/FastWAM/.venv/bin/python -B -u "$RECOVERY_ROOT/resource_watch.py" \
  --root-pid "$$" --output "$RECOVERY_TELEMETRY" --interval 10 --max-seconds 21600 &
RECOVERY_WATCH_PID=$!
printf 'RECOVERY_RESOURCE_WATCH %s %s\n' "$RECOVERY_WATCH_PID" "$RECOVERY_TELEMETRY"
for ((RECOVERY_WAIT=0; RECOVERY_WAIT<10; RECOVERY_WAIT++)); do
  if [[ -s "$RECOVERY_TELEMETRY" ]]; then
    break
  fi
  if ! kill -0 "$RECOVERY_WATCH_PID" 2>/dev/null; then
    printf 'RESOURCE_WATCH_FAILED_BEFORE_WORKER\n' >&2
    exit 1
  fi
  sleep 1
done
if [[ ! -s "$RECOVERY_TELEMETRY" ]]; then
  printf 'RESOURCE_WATCH_STARTUP_TIMEOUT\n' >&2
  exit 1
fi
# The unchanged worker owns all numerical execution, pairing and SR outputs.
bash "$ORIGINAL_ROOT/worker.sh" 0
