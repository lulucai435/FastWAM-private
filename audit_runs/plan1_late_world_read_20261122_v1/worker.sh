#!/usr/bin/env bash
set -euo pipefail
STAGE_ROOT=/data/code/FastWAM/audit_runs/plan1_late_world_read_20261122_v1
export ROLLOUT_ATTEMPT="${1:?attempt}"
exec 9>"$STAGE_ROOT/jobs/worker.lock"
flock -n 9 || exit 1
STAGE_LOG="$STAGE_ROOT/jobs/$ROLLOUT_ATTEMPT"
mkdir -p "$STAGE_LOG"
trap 'STAGE_EXIT=$?; printf "%s\n" "$STAGE_EXIT" > "$STAGE_LOG/exit_code.txt"' EXIT
bash "$STAGE_ROOT/runtime_env.sh" -c 'import subprocess,torch; used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(used)==1 and int(used[0])<600,used; assert torch.cuda.is_available(); print("CUDA_READY",torch.cuda.get_device_name(0),flush=True)'
timeout --signal=TERM --kill-after=30s 7200 bash "$STAGE_ROOT/runtime_env.sh" "$STAGE_ROOT/collect.py" > "$STAGE_LOG/collect.log" 2>&1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout --signal=TERM --kill-after=30s 7200 /data/code/FastWAM/.venv/bin/python -B "$STAGE_ROOT/analyze.py" > "$STAGE_LOG/analyze.log" 2>&1
