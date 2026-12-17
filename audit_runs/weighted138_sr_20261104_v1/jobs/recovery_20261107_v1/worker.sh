#!/usr/bin/env bash
set -euo pipefail
RECOVERY_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1/jobs/recovery_20261107_v1
ORIGINAL_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1
RECOVERY_ATTEMPT="$RECOVERY_ROOT/shard1/attempt1"
RECOVERY_WATCH_PID=
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec > >(tee "$RECOVERY_ATTEMPT/wrapper.log") 2>&1
cleanup_watch() {
  RECOVERY_EXIT=$?
  trap - EXIT TERM INT
  printf '%s\n' "$RECOVERY_EXIT" > "$RECOVERY_ATTEMPT/exit_code.txt"
  if [[ -n "$RECOVERY_WATCH_PID" ]]; then
    kill -TERM "$RECOVERY_WATCH_PID" 2>/dev/null || true
    wait "$RECOVERY_WATCH_PID" 2>/dev/null || true
  fi
  /data/code/FastWAM/.venv/bin/python -B "$RECOVERY_ROOT/recovery.py" worker-finish --exit-code "$RECOVERY_EXIT" || true
  exit "$RECOVERY_EXIT"
}
trap cleanup_watch EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
/data/code/FastWAM/.venv/bin/python -B "$RECOVERY_ROOT/recovery.py" worker-start
RECOVERY_UUID="$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$RECOVERY_ATTEMPT/telemetry"
RECOVERY_TELEMETRY="$RECOVERY_ATTEMPT/telemetry/$RECOVERY_UUID.jsonl"
/data/code/FastWAM/.venv/bin/python -B -u "$ORIGINAL_ROOT/jobs/0/recovery_20261104_v1/resource_watch.py" \
  --root-pid "$$" --output "$RECOVERY_TELEMETRY" --interval 10 --max-seconds 21600 &
RECOVERY_WATCH_PID=$!
for ((RECOVERY_WAIT=0; RECOVERY_WAIT<10; RECOVERY_WAIT++)); do
  [[ -s "$RECOVERY_TELEMETRY" ]] && break
  kill -0 "$RECOVERY_WATCH_PID" 2>/dev/null || exit 1
  sleep 1
done
[[ -s "$RECOVERY_TELEMETRY" ]] || exit 1
bash "$ORIGINAL_ROOT/worker.sh" 1
