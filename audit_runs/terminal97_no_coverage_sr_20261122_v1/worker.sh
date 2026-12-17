#!/usr/bin/env bash
set -euo pipefail
STAGE_ROOT=/data/code/FastWAM/audit_runs/terminal97_no_coverage_sr_20261122_v1
export ROLLOUT_ATTEMPT="${1:?attempt required}"
[[ "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
STAGE_LOG="$STAGE_ROOT/jobs/$ROLLOUT_ATTEMPT"
mkdir -p "$STAGE_LOG"
exec > >(tee -a "$STAGE_LOG/worker.log") 2>&1
trap 'STAGE_EXIT=$?; printf "%s\n" "$STAGE_EXIT" > "$STAGE_LOG/exit_code.txt"' EXIT
exec 9>"$STAGE_ROOT/jobs/worker.lock"
flock -n 9 || { echo 'Another worker owns this experiment'; exit 1; }
if [[ -f "$STAGE_ROOT/jobs/0/COMPLETE.json" ]]; then
  echo 'Experiment already complete'; exit 0
fi
bash "$STAGE_ROOT/runtime_env.sh" -c 'import subprocess,torch; used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(used)==1 and int(used[0])<600, used; assert torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name(0); assert torch.backends.cudnn.version()==90701; print("CUDA_READY",torch.cuda.get_device_name(0),flush=True)'
timeout --signal=TERM --kill-after=30s 172800 bash "$STAGE_ROOT/runtime_env.sh" "$STAGE_ROOT/run_shard.py" 0
