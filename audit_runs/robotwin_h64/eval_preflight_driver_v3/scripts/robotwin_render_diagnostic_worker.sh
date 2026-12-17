#!/usr/bin/env bash
set -euo pipefail
# Model-free diagnostic only. This script does not allocate resources.
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=15s 15m bash "${BASH_SOURCE[0]}" --bounded
fi
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export PYTHONPATH="/data/code/FastWAM/data/robotwin_h64_assets/runtime_extra_deps_v1:/data/code/FastWAM/data/robotwin_h64_assets/runtime_deps_v1/rmbench_eval_deps:/data/code/FastWAM/data/robotwin_h64_assets/runtime_deps_v1/curobo-v0.7.8/src"
export OMP_NUM_THREADS=2
ulimit -c 0
exec python -u "$(dirname "${BASH_SOURCE[0]}")/diagnose_robotwin_render.py" \
  --robotwin-root /data/code/FastWAM/audit_runs/robotwin_h64/eval_source_v4/third_party/RoboTwin \
  --output /data/code/FastWAM/audit_runs/robotwin_h64/gpu_render_diagnostic_v1_spot
