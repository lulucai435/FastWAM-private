#!/usr/bin/env bash
set -euo pipefail
experiment=$(cd "$(dirname "$0")" && pwd)
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$experiment"
exec >> "$experiment/pipeline.log" 2>&1
date -Is
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
bash "$experiment/worker.sh"
/data/code/FastWAM/.venv/bin/python -Bu "$experiment/closed_loop.py"
date -Is
