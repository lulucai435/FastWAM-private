#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
attempt=${1:?supply a unique SCO attempt name}
[[ "$attempt" =~ ^[a-zA-Z0-9_-]+$ ]]
job="$root/jobs/sco/$attempt"
mkdir -p "$job"
exec 9>>"$root/jobs/sco/bac75.lock"
flock -n 9 || { echo "BAC75 SCO worker already active" >&2; exit 73; }
exec > >(tee -a "$job/worker.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$job/EXIT_CODE"' EXIT
export SR_SHARD=bac50
export FASTWAM_BAC_RUNTIME_ENV="$root/closed_loop/runtime_env.sh"
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$root"
printf 'startup\n' > "$job/PHASE"
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
bash "$FASTWAM_BAC_RUNTIME_ENV" -c 'import torch; print("CUDA_READY",torch.cuda.get_device_name(),torch.backends.cudnn.version()); assert torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701'
bash "$FASTWAM_BAC_RUNTIME_ENV" "$root/../task_terminal97_all50_20261125_v1/closed_loop/robotwin_root/script/test_render.py"
printf 'calibration\n' > "$job/PHASE"
if [[ ! -f "$root/CALIBRATION_COMPLETE.json" ]]; then
    bash "$root/run_calibration.sh"
fi
printf 'closed_loop\n' > "$job/PHASE"
"$root/../../.venv/bin/python" -B "$root/sco_score.py" "$job"
printf 'complete\n' > "$job/PHASE"
