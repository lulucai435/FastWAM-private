#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
arm=${1:?expected bac75 or full300}
shift
[[ "$arm" == bac75 || "$arm" == full300 ]]
[[ $# -ge 1 ]]
unset ACS_ADMISSION_ONLY
export SR_SHARD="static_${arm}_${1}"
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
py="$root/../../.venv/bin/python"
"$py" -B prepare.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash runtime_env.sh -c 'import torch; assert torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701; print("CUDA_READY",torch.cuda.get_device_name(0),flush=True)'
bash runtime_env.sh "$root/../acs50_10scenes_20261126_v1/robotwin_root/script/test_render.py"
exec "$py" -B score.py "$arm" "$@"
