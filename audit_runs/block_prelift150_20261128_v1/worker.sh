#!/usr/bin/env bash
set -euo pipefail
cd /data/code/FastWAM/audit_runs/block_prelift150_20261128_v1
exec 9>job/worker.lock
flock -n 9
attempt_dir="job/${1:-.}"
exec > >(tee -a "$attempt_dir/worker.log") 2>&1
trap 'echo "$?" >"$attempt_dir/exit_code"' EXIT
sha256sum --quiet -c manifest.sha256
export SR_TASK=handover_block SR_METHOD=search SR_OUTPUT="$PWD/runs"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash ../phase_budget_closed_loop_20261125_v1/runtime_env_sco.sh "$PWD/run_intervention.py"
