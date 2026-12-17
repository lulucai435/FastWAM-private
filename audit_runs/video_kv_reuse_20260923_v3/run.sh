#!/usr/bin/env bash
set -euo pipefail
if [[ "${KV_AUDIT_TIMED:-0}" != 1 ]]; then
  export KV_AUDIT_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 14400 bash "$0"
fi
KV_ROOT=/data/code/FastWAM/audit_runs/video_kv_reuse_20260923_v3
KV_HARNESS=/data/code/FastWAM/audit_runs/video_kv_reuse_20260923_v1/frozen_v1
KV_SHARED=/data/code/FastWAM/audit_runs/previous_action_refinement_20260922_v1/frozen_v1
KV_SOURCE=/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2
KV_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
KV_OUTPUT=/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v3
test ! -e "${KV_OUTPUT}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${KV_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${KV_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-kv-reuse-mesa
export MPLCONFIGDIR=/tmp/fastwam-kv-reuse-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-kv-reuse-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${KV_HARNESS}:${KV_SHARED}:${KV_SOURCE}:${KV_SOURCE}/src:${KV_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
/data/code/FastWAM/.venv/bin/python "${KV_ROOT}/preflight.py"
cd "${KV_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -u "${KV_HARNESS}/run_video_kv_reuse_audit.py" \
  --source "${KV_SOURCE}" --shared "${KV_SHARED}" --assets "${KV_ASSETS}" --output "${KV_OUTPUT}" \
  --accept-implicit-proprio 2>&1 | tee "${KV_ROOT}/worker_v3.log"
/data/code/FastWAM/.venv/bin/python "${KV_HARNESS}/analyze_video_kv_reuse_audit.py" \
  --shared "${KV_SHARED}" --output "${KV_OUTPUT}"
