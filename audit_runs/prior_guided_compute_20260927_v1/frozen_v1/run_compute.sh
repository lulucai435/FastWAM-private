#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash run_compute.sh FROZEN_CONFIRMED_PLAN.json UNIQUE_OUTPUT_DIR' >&2
  exit 2
fi
if [[ "${PRIOR_COMPUTE_TIMED:-0}" != 1 ]]; then
  export PRIOR_COMPUTE_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 21600 bash "$0" "$@"
fi
PRIOR_COMPUTE_ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
PRIOR_COMPUTE_PLAN=$1
PRIOR_COMPUTE_OUTPUT=$2
PRIOR_COMPUTE_PYTHON=/data/code/FastWAM/.venv/bin/python
test -f "${PRIOR_COMPUTE_PLAN}"
test ! -e "${PRIOR_COMPUTE_OUTPUT}"
test ! -e "${PRIOR_COMPUTE_OUTPUT}.worker.log"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
PRIOR_COMPUTE_SOURCE=$("${PRIOR_COMPUTE_PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "${PRIOR_COMPUTE_PLAN}")
export LIBERO_CONFIG_PATH="${PRIOR_COMPUTE_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
PRIOR_COMPUTE_TMP=$(mktemp -d /tmp/fastwam-prior-compute-XXXXXX)
export TORCHINDUCTOR_CACHE_DIR="${PRIOR_COMPUTE_TMP}/inductor"
export TRITON_CACHE_DIR="${PRIOR_COMPUTE_TMP}/triton"
export MESA_SHADER_CACHE_DIR="${PRIOR_COMPUTE_TMP}/mesa"
export MPLCONFIGDIR="${PRIOR_COMPUTE_TMP}/mpl"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${PRIOR_COMPUTE_ROOT}:${PRIOR_COMPUTE_SOURCE}:${PRIOR_COMPUTE_SOURCE}/src:${PRIOR_COMPUTE_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${PRIOR_COMPUTE_SOURCE}"
# Read-only gate before CUDA initialization. No default or auto-confirmed plan.
"${PRIOR_COMPUTE_PYTHON}" -c 'import sys; from collect_compute import validate_plan; validate_plan(sys.argv[1]); print("CONFIRMED_FROZEN_PLAN_VALID")' "${PRIOR_COMPUTE_PLAN}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PRIOR_COMPUTE_PYTHON}" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
"${PRIOR_COMPUTE_PYTHON}" -u "${PRIOR_COMPUTE_ROOT}/collect_compute.py" --plan "${PRIOR_COMPUTE_PLAN}" --output "${PRIOR_COMPUTE_OUTPUT}" 2>&1 | tee "${PRIOR_COMPUTE_OUTPUT}.worker.log"
"${PRIOR_COMPUTE_PYTHON}" -u "${PRIOR_COMPUTE_ROOT}/review_compute.py" --raw "${PRIOR_COMPUTE_OUTPUT}" --output "${PRIOR_COMPUTE_OUTPUT}/analysis" 2>&1 | tee "${PRIOR_COMPUTE_OUTPUT}.review.log"
