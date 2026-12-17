#!/usr/bin/env bash
set -euo pipefail
if [[ "${PREACTION_TIMED:-0}" != 1 ]]; then
  export PREACTION_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 7200 bash "$0"
fi
PREACTION_ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
PREACTION_SOURCE="${PREACTION_ROOT}/source_v1"
PREACTION_PYTHON=/data/code/FastWAM/.venv/bin/python
PREACTION_OUTPUT=/data/ckpt/FastWAM/audits/20260927_preaction_layers_v1
test ! -e "${PREACTION_OUTPUT}"
test ! -e "${PREACTION_OUTPUT}.worker.log"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${PREACTION_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export DIFFSYNTH_SKIP_DOWNLOAD=true MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
PREACTION_TMP=$(mktemp -d /tmp/fastwam-preaction-XXXXXX)
export TORCHINDUCTOR_CACHE_DIR="${PREACTION_TMP}/inductor"
export TRITON_CACHE_DIR="${PREACTION_TMP}/triton"
export MESA_SHADER_CACHE_DIR="${PREACTION_TMP}/mesa"
export MPLCONFIGDIR="${PREACTION_TMP}/mpl"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="${PREACTION_ROOT}:${PREACTION_SOURCE}:${PREACTION_SOURCE}/src:${PREACTION_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${PREACTION_SOURCE}"
"${PREACTION_PYTHON}" -c 'import sys; from io_utils import validate_plan; validate_plan(sys.argv[1]); print("FROZEN_PLAN_VALID")' "${PREACTION_ROOT}/RUN_PLAN.json"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PREACTION_PYTHON}" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
"${PREACTION_PYTHON}" -u "${PREACTION_ROOT}/collect.py" --plan "${PREACTION_ROOT}/RUN_PLAN.json" 2>&1 | tee "${PREACTION_OUTPUT}.worker.log"
