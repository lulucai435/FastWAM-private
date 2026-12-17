#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=15s 15m bash "${BASH_SOURCE[0]}" --bounded
fi
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Diagnostic process only: do not change Conda symlinks or host libraries.
test -f /lib/x86_64-linux-gnu/libffi.so.7
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
elif [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
else
  echo 'No installed NVIDIA Vulkan ICD; refusing to invent or install a driver.' >&2
  exit 1
fi
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export PYTHONPATH="/data/code/FastWAM/data/robotwin_h64_assets/runtime_extra_deps_v1:/data/code/FastWAM/data/robotwin_h64_assets/runtime_deps_v1/rmbench_eval_deps:/data/code/FastWAM/data/robotwin_h64_assets/runtime_deps_v1/curobo-v0.7.8/src"
export OMP_NUM_THREADS=2
ulimit -c 0
python -c 'import ctypes; ctypes.CDLL("/lib/x86_64-linux-gnu/libwayland-client.so.0"); print("WAYLAND_LOAD_PASSED", flush=True)'
exec python -u /data/code/FastWAM/audit_runs/robotwin_h64/render_diagnostic_source_v1/scripts/diagnose_robotwin_render.py \
  --robotwin-root /data/code/FastWAM/audit_runs/robotwin_h64/eval_source_v4/third_party/RoboTwin \
  --output /data/code/FastWAM/audit_runs/robotwin_h64/gpu_render_diagnostic_v2_spot
