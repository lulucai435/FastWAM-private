#!/usr/bin/env bash
set -euo pipefail
if [[ "${KV_RELIABILITY_TIMED:-0}" != 1 ]]; then
  export KV_RELIABILITY_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 10800 bash "$0"
fi
KV_RELIABILITY_ROOT=/data/code/FastWAM/audit_runs/future_kv_reliability_20260925_v1/frozen_v1
KV_RELIABILITY_SOURCE=/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1
KV_RELIABILITY_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
KV_RELIABILITY_OUTPUT=/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1
test ! -e "${KV_RELIABILITY_OUTPUT}"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${KV_RELIABILITY_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${KV_RELIABILITY_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-kv-reliability-mesa
export MPLCONFIGDIR=/tmp/fastwam-kv-reliability-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-kv-reliability-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${KV_RELIABILITY_ROOT}:${KV_RELIABILITY_SOURCE}:${KV_RELIABILITY_SOURCE}/src:${KV_RELIABILITY_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${KV_RELIABILITY_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
/data/code/FastWAM/.venv/bin/python -u "${KV_RELIABILITY_ROOT}/extract.py" --output "${KV_RELIABILITY_OUTPUT}" 2>&1 | tee "${KV_RELIABILITY_ROOT}/../worker_v1.log"
/data/code/FastWAM/.venv/bin/python -u "${KV_RELIABILITY_ROOT}/finalize.py" --output "${KV_RELIABILITY_OUTPUT}" 2>&1 | tee "${KV_RELIABILITY_ROOT}/../analysis_v1.log"
