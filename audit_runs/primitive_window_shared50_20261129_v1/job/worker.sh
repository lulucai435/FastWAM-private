#!/usr/bin/env bash
set -euo pipefail
cd /data/code/FastWAM/audit_runs/primitive_window_shared50_20261129_v1
exec 9>job/worker.lock
flock -n 9
exec > >(tee -a job/worker.log) 2>&1
trap 'echo "$?" >job/exit_code' EXIT
sha256sum --quiet -c manifest.sha256
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export SR_METHOD=search SR_SHARD=primitive_shared
for SR_TASK in handover_block handover_mic move_pillbottle_pad move_stapler_pad; do
    export SR_TASK SR_OUTPUT="$PWD/runs/$SR_TASK"
    bash runtime_env.sh "$PWD/run.py"
done
/data/code/FastWAM/.venv/bin/python -B summarize.py >job/results.tmp
mv job/results.tmp results.json
