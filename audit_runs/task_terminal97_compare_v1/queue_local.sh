#!/usr/bin/env bash
set -euo pipefail
task_run="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
first_run="$task_run/../first_plan_complete120_20261125_v1"
mkdir -p "$task_run/jobs"
exec 9>"$task_run/jobs/gpu_queue.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$task_run/jobs/GPU_EXIT_CODE"' EXIT
echo "WAITING_FOR_FIRST_PLAN_WORKER_AND_INPUTS"
exec 8<"$first_run/jobs/worker.lock"
wait_until=$((SECONDS+90000))
until [[ -s "$task_run/inputs/calibration/INPUTS.json" && -s "$task_run/inputs/validation/INPUTS.json" ]] &&
    flock -n -x 8; do
    [[ "$SECONDS" -lt "$wait_until" ]] || { echo "Calibration queue timed out"; exit 1; }
    sleep 30
done
if [[ ! -s "$first_run/jobs/COMPLETE.json" ]]; then
    echo "First-plan worker has exited. Starting the independent calibration after checking the GPU."
fi
cd "$task_run"
bash runtime_env.sh -c 'import subprocess,torch; used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(used)==1 and int(used[0])<600,used; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print("CALIBRATION_CUDA_READY",torch.cuda.get_device_name())'
timeout --signal=TERM --kill-after=60s 21600 bash runtime_env.sh compare.py
