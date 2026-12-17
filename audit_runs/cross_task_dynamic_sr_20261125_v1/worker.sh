#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export SR_SHARD="${1:?require shard id}"
export ROLLOUT_ATTEMPT="${2:?require attempt name}"
[[ "$SR_SHARD" =~ ^s[0-3]$ && "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
job="$root/jobs/$SR_SHARD"
log="$job/$ROLLOUT_ATTEMPT"
mkdir -p "$log"
exec 9>"$job/worker.lock"
flock -n 9
exec > >(tee -a "$log/worker.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$log/EXIT_CODE"' EXIT
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version,mig.mode.current --format=csv
bash "$root/runtime_env_sco.sh" -c 'import torch; print("CUDA_READY",torch.cuda.get_device_name()); assert torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701'
bash "$root/runtime_env_sco.sh" "$root/robotwin_root/script/test_render.py"
python=/data/code/FastWAM/.venv/bin/python
"$python" -B -c 'from common import verify; verify()'
"$python" -B -c 'import json,sys; print(*json.load(open("PROTOCOL.json"))["shards"][sys.argv[1]],sep="\n")' "$SR_SHARD" > "$log/tasks.txt"
mapfile -t tasks < "$log/tasks.txt"
[[ ${#tasks[@]} -gt 0 ]]
failed=()
for task in "${tasks[@]}"; do
    [[ "$task" =~ ^[a-z0-9_]+$ ]]
    export SR_TASK="$task"
    mkdir -p "$root/jobs/$task"
    echo "TASK_START $SR_TASK"
    if bash "$root/runtime_env_sco.sh" "$root/runner.py" "$task"; then
        echo "TASK_DONE $task"
    else
        status=$?
        echo "TASK_FAILED $task exit=$status"
        # Renderer and hardware failures persist between tasks on the same worker.
        child_log="$root/runs/$task/search/worker_${ROLLOUT_ATTEMPT}.log"
        if [[ -f "$child_log" ]] && tail -n 80 "$child_log" | grep -Ei 'VK_ERROR_DEVICE_LOST|failed to create.*Vulkan|failed to find a physical device|no compatible rendering device|CUDA error: (device has been lost|uncorrectable ECC error|initialization error)'; then
            echo "WORKER_HARDWARE_FAILURE $task"
            exit "$status"
        fi
        failed+=("$task")
    fi
done
if [[ ${#failed[@]} -gt 0 ]]; then
    printf '%s\n' "${failed[@]}" > "$log/failed_tasks.txt"
    exit 1
fi
