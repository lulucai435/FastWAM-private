#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
task=${1:?supply task}
attempt=${2:?supply SCO attempt identifier}
[[ "$task" =~ ^[a-z0-9_]+$ && "$attempt" =~ ^[a-zA-Z0-9_-]+$ ]]
export SR_SHARD="${SR_SHARD:-$attempt}"
job="$root/jobs/$task"
mkdir -p "$job"
exec 9>>"$job/worker.lock"
flock -n 9 || exit 75
cd "$root"
exec bash "$root/runtime_env_sco.sh" "$root/runner.py" "$task" "$attempt"
