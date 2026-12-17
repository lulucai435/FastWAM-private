#!/usr/bin/env bash
set -euo pipefail
if [[ "${HEAD_AUDIT_TIMED:-0}" != 1 ]]; then
  export HEAD_AUDIT_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 14400 bash "$0"
fi
HEAD_AUDIT_ROOT=/data/code/FastWAM/audit_runs/action_video_heads_20260926_v1/frozen_v1
HEAD_AUDIT_SOURCE=/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2
HEAD_AUDIT_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
HEAD_AUDIT_OUTPUT=/data/code/FastWAM/audit_runs/action_video_heads_20260926_v1/results_v1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="${HEAD_AUDIT_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${HEAD_AUDIT_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/head-audit-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/head-audit-inductor
export PYTHONPATH="${HEAD_AUDIT_ROOT}:${HEAD_AUDIT_SOURCE}:${HEAD_AUDIT_SOURCE}/src:${HEAD_AUDIT_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${HEAD_AUDIT_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
/data/code/FastWAM/.venv/bin/python -u "${HEAD_AUDIT_ROOT}/run.py" --output "${HEAD_AUDIT_OUTPUT}"
