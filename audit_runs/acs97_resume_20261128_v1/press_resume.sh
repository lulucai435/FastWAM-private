#!/usr/bin/env bash
set -euo pipefail
recovery=$(cd "$(dirname "$0")" && pwd)
study="$recovery/../acs50_noprefix_10scenes_20261126_v1"
export SR_SHARD=${1:?shard required} ROLLOUT_ATTEMPT=${2:?attempt required}
[[ "$SR_SHARD" =~ ^[a-zA-Z0-9_-]+$ && "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
export SR_TASK=press_stapler SR_METHOD=search ACS_ADMISSION_ONLY=0
export SR_OUTPUT="$(cd "$study" && pwd)/runs/press_stapler/search"
exec 8>>"$study/jobs/press_stapler/worker.lock"
flock -x 8
exec bash "$study/runtime_env.sh" "$recovery/press_resume.py"
