#!/usr/bin/env bash
set -euo pipefail
cd /data/code/FastWAM/audit_runs/skill_budget_v2_20261217
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SR_METHOD=search SR_SHARD="slot_$1" SR_ARM=fixed68
export ROLLOUT_ATTEMPT="$(date +%s)-$$"
export SR_OUTPUT="$PWD/logs/$SR_SHARD/$ROLLOUT_ATTEMPT"
mkdir -p "$SR_OUTPUT" "cache/$SR_SHARD"
exec 9>"logs/$SR_SHARD/slot.lock"
flock -n 9
exec >> "$SR_OUTPUT/worker.log" 2>&1
nvidia-smi --query-gpu=name,uuid --format=csv
export EXT_SEED="$(mktemp -d "$PWD/cache/$SR_SHARD/extension_XXXXXXXX")"
cp -a ../handover_dose1000_20261216_v1/cache/handover_block_0/torch_extensions "$EXT_SEED/"
bash runtime_env.sh -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1'
exec /data/code/FastWAM/.venv/bin/python -B dispatch.py
