#!/usr/bin/env bash
set -euo pipefail
if [[ "${SIGMA_A_TIMED:-0}" != 1 ]]; then
  export SIGMA_A_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 7200 bash "$0"
fi
SIGMA_A_ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
SIGMA_A_SOURCE="${SIGMA_A_ROOT}/source_v1"
SIGMA_A_PYTHON=/data/code/FastWAM/.venv/bin/python
SIGMA_A_OUTPUT=/data/ckpt/FastWAM/audits/20260928_two_stage_sigma_a_v1
test ! -e "${SIGMA_A_OUTPUT}"
test ! -e "${SIGMA_A_OUTPUT}.worker.log"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${SIGMA_A_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export DIFFSYNTH_SKIP_DOWNLOAD=true MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
SIGMA_A_TMP=$(mktemp -d /tmp/fastwam-sigma-a-XXXXXX)
export TORCHINDUCTOR_CACHE_DIR="${SIGMA_A_TMP}/inductor" TRITON_CACHE_DIR="${SIGMA_A_TMP}/triton"
export MESA_SHADER_CACHE_DIR="${SIGMA_A_TMP}/mesa" MPLCONFIGDIR="${SIGMA_A_TMP}/mpl"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${SIGMA_A_ROOT}:${SIGMA_A_SOURCE}:${SIGMA_A_SOURCE}/src:${SIGMA_A_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${SIGMA_A_SOURCE}"
"${SIGMA_A_PYTHON}" -c 'import sys; from io_utils import validate_plan; p=validate_plan(sys.argv[1]); assert p["gpu_authorized"]; print("AUTHORIZED_FROZEN_PLAN_VALID")' "${SIGMA_A_ROOT}/RUN_PLAN.json"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${SIGMA_A_PYTHON}" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
"${SIGMA_A_PYTHON}" -u "${SIGMA_A_ROOT}/collect_a.py" --plan "${SIGMA_A_ROOT}/RUN_PLAN.json" 2>&1 | tee "${SIGMA_A_OUTPUT}.worker.log"
