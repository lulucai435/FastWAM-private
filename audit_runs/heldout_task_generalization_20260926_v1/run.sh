#!/usr/bin/env bash
set -euo pipefail
if [[ "${HELDOUT_TIMED:-0}" != 1 ]]; then
  export HELDOUT_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 14400 bash "$0"
fi
HELDOUT_ROOT=/data/code/FastWAM/audit_runs/heldout_task_generalization_20260926_v1/frozen_v1
HELDOUT_SOURCE=/data/code/FastWAM/audit_runs/future_prior_e16_pilot_20260919_v1/source
HELDOUT_OUTPUT=/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1
test ! -e "${HELDOUT_OUTPUT}"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${HELDOUT_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
HELDOUT_TMP=$(mktemp -d /tmp/fastwam-heldout-XXXXXX)
export TORCHINDUCTOR_CACHE_DIR="${HELDOUT_TMP}/inductor"
export TRITON_CACHE_DIR="${HELDOUT_TMP}/triton"
export MESA_SHADER_CACHE_DIR="${HELDOUT_TMP}/mesa"
export MPLCONFIGDIR="${HELDOUT_TMP}/mpl"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${HELDOUT_ROOT}:${HELDOUT_SOURCE}:${HELDOUT_SOURCE}/src:${HELDOUT_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${HELDOUT_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
/data/code/FastWAM/.venv/bin/python -u "${HELDOUT_ROOT}/pipeline.py" --output "${HELDOUT_OUTPUT}" 2>&1 | tee "${HELDOUT_ROOT}/../worker_v1.log"
