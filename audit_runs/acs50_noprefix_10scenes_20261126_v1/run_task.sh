#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
task=${1:?native task required}
export SR_SHARD=${2:?shard required} ROLLOUT_ATTEMPT=${3:?attempt required}
[[ "$task" =~ ^[a-z0-9_]+$ && "$SR_SHARD" =~ ^[a-zA-Z0-9_-]+$ && "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
cd "$root"
source_campaign="$root/../acs50_10scenes_20261126_v1"
mkdir -p "jobs/$task"
exec 8>>"jobs/$task/worker.lock"
flock -x 8
for ((scene = 0; scene < 10; scene++)); do
  printf -v filename '%04d.json' "$scene"
  if [[ ! -f "$source_campaign/pairs/$task/$filename" ]]; then
    # Source admission and the original ACS run share the source task's lock.
    bash "$source_campaign/run_task.sh" "$task" "noprefix_${SR_SHARD}" "$ROLLOUT_ATTEMPT" --admit-only
    break
  fi
done
/data/code/FastWAM/.venv/bin/python -B - "$task" <<'PY'
import sys
from common import canonical_pair
for scene in range(10):
    canonical_pair(sys.argv[1], 2 * scene)
PY
exec bash runtime_env.sh runner.py "$task"
