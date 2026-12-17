#!/usr/bin/env bash
set -euo pipefail
PHASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SR_TASK="${1:?task shard required}"
case "$SR_TASK" in
    handover_block|hanging_mug) ;;
    *) exit 2 ;;
esac
export ROLLOUT_ATTEMPT="${2:?attempt required}"
[[ "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
PHASE_JOB="$PHASE_ROOT/jobs/$SR_TASK"
PHASE_LOG="$PHASE_JOB/$ROLLOUT_ATTEMPT"
mkdir -p "$PHASE_LOG"
exec 9>"$PHASE_JOB/worker.lock"
flock -n 9
exec > >(tee -a "$PHASE_LOG/worker.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$PHASE_LOG/EXIT_CODE"' EXIT
nvidia-smi --query-gpu=index,name,memory.total,driver_version,mig.mode.current --format=csv
bash "$PHASE_ROOT/runtime_env_sco.sh" -c 'import torch; print("CUDA_READY",torch.cuda.get_device_name()); assert torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701'
bash "$PHASE_ROOT/runtime_env_sco.sh" "$PHASE_ROOT/runner.py" "$SR_TASK"
