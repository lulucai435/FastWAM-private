#!/usr/bin/env bash
set -euo pipefail
if [[ "${HEAD_V2_TIMED:-0}" != 1 ]]; then
  export HEAD_V2_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 14400 bash "$0"
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE=/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2
ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
OUT=/data/code/FastWAM/audit_runs/action_head_interaction_20260927_v2/results_v2
LOG=/data/code/FastWAM/audit_runs/action_head_interaction_20260927_v2/WORKER.log
exec > >(tee -a "${LOG}") 2>&1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="${SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/head-v2-mpl
export UV_CACHE_DIR=/data/code/FastWAM/.uv-cache
export PYTHONPATH="${ROOT}:${SOURCE}:${SOURCE}/src:${SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,uuid --format=csv
PROJECT_PYTHON=/data/code/FastWAM/.venv/bin/python
if command -v uv >/dev/null 2>&1; then
  run_python() { uv run --no-project --offline --python "${PROJECT_PYTHON}" python "$@"; }
  echo "Using uv with the existing project .venv"
else
  run_python() { "${PROJECT_PYTHON}" "$@"; }
  echo "uv CLI absent on worker; using the existing project .venv Python"
fi
run_python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
run_python -m pytest -q "${ROOT}/test_observer.py" --junitxml=/data/code/FastWAM/audit_runs/action_head_interaction_20260927_v2/TEST_RESULTS.xml
run_python -u "${ROOT}/run.py" --output "${OUT}"
run_python -u "${ROOT}/independent_review.py" "${OUT}"
run_python -u "${ROOT}/analyze.py" "${OUT}"
run_python -u "${ROOT}/report.py" "${OUT}"
run_python -u "${ROOT}/completion_audit.py" "${OUT}"
