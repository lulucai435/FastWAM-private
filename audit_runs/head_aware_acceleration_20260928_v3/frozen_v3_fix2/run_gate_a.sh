#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "${ROOT}")"
SOURCE=/data/code/FastWAM/audit_runs/head_aware_acceleration_20260928_v3/source_v3_fix1
ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
OUT="${BASE}/results_v3"
LOG="${BASE}/GATE_A_WORKER.log"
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
export MPLCONFIGDIR=/tmp/head-v3-mpl
export UV_CACHE_DIR=/data/code/FastWAM/.uv-cache
export TORCHINDUCTOR_CACHE_DIR=/data/code/FastWAM/.torchinductor-cache-head-v3
export PYTHONPATH="${ROOT}:${SOURCE}:${SOURCE}/src:${SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,uuid --format=csv
PROJECT_PYTHON=/data/code/FastWAM/.venv/bin/python
if command -v uv >/dev/null 2>&1; then
  RUN_PYTHON=(uv run --no-project --offline --python "${PROJECT_PYTHON}" python)
  echo "Using uv with the existing project .venv"
else
  RUN_PYTHON=("${PROJECT_PYTHON}")
  echo "uv CLI absent; using the existing project .venv Python"
fi
"${RUN_PYTHON[@]}" -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0))'
"${RUN_PYTHON[@]}" -m pytest -q "${ROOT}/test_gate_a.py" --junitxml="${BASE}/GATE_A_TEST_RESULTS.xml"
timeout --signal=TERM --kill-after=30s 7200 "${RUN_PYTHON[@]}" -u "${ROOT}/gate_a.py" --output "${OUT}"
