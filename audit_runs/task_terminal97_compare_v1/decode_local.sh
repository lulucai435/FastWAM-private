#!/usr/bin/env bash
set -euo pipefail
run=/data/code/FastWAM/audit_runs/task_terminal97_compare_v1
env_script=$run/runtime_env.sh
mkdir -p "$run/jobs"
exec 9>"$run/jobs/decode.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=""
for split in calibration validation; do
    bash "$env_script" "$run/decode_inputs.py" "$split"
done
