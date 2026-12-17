#!/usr/bin/env bash
set -euo pipefail
PHASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RGB_ROOT="$PHASE_ROOT/../rgb_action_phase_20261125_v1"
mkdir -p "$PHASE_ROOT/jobs" "$RGB_ROOT/jobs"
exec 9>"$PHASE_ROOT/jobs/sco.lock"
flock -n 9
export ROLLOUT_ATTEMPT=sco_01
exec > >(tee -a "$PHASE_ROOT/jobs/worker.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$PHASE_ROOT/jobs/EXIT_CODE"' EXIT
BASE_PY=/data/code/FastWAM/.venv/bin/python
(cd "$PHASE_ROOT" && "$BASE_PY" -B -c 'from common import verify; verify()')
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
rgb_status=0
CUDA_VISIBLE_DEVICES="" "$BASE_PY" -u "$RGB_ROOT/compare.py" > "$RGB_ROOT/jobs/sco_01.log" 2>&1 || rgb_status=$?
printf '%s\n' "$rgb_status" > "$RGB_ROOT/jobs/EXIT_CODE"
nvidia-smi --query-gpu=index,name,memory.total,driver_version,mig.mode.current --format=csv
bash "$PHASE_ROOT/runtime_env_sco.sh" -c 'import torch; print("CUDA_READY", torch.cuda.get_device_name()); assert torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701'
bash "$PHASE_ROOT/runtime_env_sco.sh" "$PHASE_ROOT/runner.py"
exit "$rgb_status"
