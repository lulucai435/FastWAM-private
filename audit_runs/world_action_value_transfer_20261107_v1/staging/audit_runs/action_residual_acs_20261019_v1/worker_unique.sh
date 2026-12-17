#!/usr/bin/env bash
# Recovery launcher only; leave the sealed experiment and failed a1 evidence intact.
# Each launch (including a console copy) gets a separate log, cache and attempt.
set -euo pipefail
AUDIT_ROOT=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
AUDIT_LABEL="${1:-recovery}"
if (( $# )); then shift; fi
if [[ ! "$AUDIT_LABEL" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo 'Invalid attempt label' >&2
  exit 2
fi
AUDIT_UUID="$(cat /proc/sys/kernel/random/uuid)"
AUDIT_ATTEMPT="${AUDIT_LABEL}_${AUDIT_UUID}"
printf 'UNIQUE_AUDIT_ATTEMPT %s\n' "$AUDIT_ATTEMPT"
exec bash "$AUDIT_ROOT/worker.sh" "$AUDIT_ATTEMPT" "$@"
