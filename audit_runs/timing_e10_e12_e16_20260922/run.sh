#!/usr/bin/env bash
set -euo pipefail
TIMING_ROOT=/data/code/FastWAM/audit_runs/timing_e10_e12_e16_20260922/frozen_v1
TIMING_SOURCE=/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2
TIMING_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
TIMING_OUTPUT=/data/ckpt/FastWAM/audits/20260922_timing_e10_e12_e16_v1
test ! -e "${TIMING_OUTPUT}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${TIMING_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${TIMING_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-timing-mesa
export MPLCONFIGDIR=/tmp/fastwam-timing-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-timing-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${TIMING_SOURCE}:${TIMING_SOURCE}/src:${TIMING_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${TIMING_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.device_count() == 1'
exec timeout --signal=TERM --kill-after=30s 1800 /data/code/FastWAM/.venv/bin/python -u \
  "${TIMING_ROOT}/benchmark.py" --source "${TIMING_SOURCE}" --assets "${TIMING_ASSETS}" \
  --collection /data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1/collection \
  --output "${TIMING_OUTPUT}"
