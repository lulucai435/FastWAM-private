#!/usr/bin/env bash
set -euo pipefail
route_root=$(cd "$(dirname "$0")" && pwd)
export SR_ARM="${1:?arm}" SR_TASK="${2:?task}" ROLLOUT_ATTEMPT="${3:?attempt}"
[[ "$SR_ARM" =~ ^(edge|anticipate|random)$ ]]
[[ "$SR_TASK" =~ ^[a-z0-9_]+$ && "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
unset ACS_ADMISSION_ONLY
exec /data/code/FastWAM/.venv/bin/python -B "$route_root/runner.py"
