#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
task=${1:?native task}
export SR_SHARD=${2:?shard name} ROLLOUT_ATTEMPT=${3:?attempt}
[[ "$task" =~ ^[a-z0-9_]+$ && "$SR_SHARD" =~ ^[a-zA-Z0-9_-]+$ && "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
cd "$root"
mkdir -p "jobs/$task"
exec 9>>"jobs/$task/worker.lock"
flock -x 9
case "${4:-}" in
  --admit-only) bash runtime_env.sh runner.py "$task" --admit-only ;;
  "") /data/code/FastWAM/.venv/bin/python -B reuse.py "$task"
      bash runtime_env.sh runner.py "$task" ;;
  *) exit 2 ;;
esac
