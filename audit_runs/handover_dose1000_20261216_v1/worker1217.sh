#!/usr/bin/env bash
set -euo pipefail
cd /data/code/FastWAM/audit_runs/handover_dose1000_20261216_v1
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SR_METHOD=search SR_TASK="$1" SR_SHARD="${1}_$2" SR_ARM=fixed68
export ROLLOUT_ATTEMPT="$(date +%s)-$$"
export SR_OUTPUT="$PWD/logs/$SR_SHARD/$ROLLOUT_ATTEMPT"
mkdir -p "$SR_OUTPUT"
exec 9>"logs/$SR_SHARD/run.lock"
flock -n 9
exec >> "$SR_OUTPUT/worker.log" 2>&1
# Isolate all mutable JIT state from interrupted workers.
export SR_SHARD="$(basename "$(mktemp -d "$PWD/cache/${SR_SHARD}_1217_XXXXXXXX")")"
echo "Fresh cache $SR_SHARD at $(date -Is)"
cp -a cache/handover_block_0/torch_extensions "cache/$SR_SHARD/"
for ext in kinematics_fused_cu geom_cu tensor_step_cu lbfgs_step_cu line_search_cu; do
  dir="cache/$SR_SHARD/torch_extensions/$ext"
  [[ -s "$dir/$ext.so" && ! -e "$dir/lock" ]]
done
echo "Seeded five extensions at $(date -Is)"
nvidia-smi --query-gpu=name,uuid --format=csv
bash runtime_env.sh -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0))'
for ((start=50*$2;start<50*($2+1);start+=5)); do
  if /data/code/FastWAM/.venv/bin/python -B verify.py "$1" "$start"; then continue; fi
  if ! bash runtime_env.sh "$PWD/run.py" "$start" > "$SR_OUTPUT/$start.log" 2>&1; then
    tail -30 "$SR_OUTPUT/$start.log"
    bash runtime_env.sh "$PWD/run.py" "$start" > "$SR_OUTPUT/$start.retry.log" 2>&1
  fi
  /data/code/FastWAM/.venv/bin/python -B verify.py "$1" "$start"
done
