#!/usr/bin/env bash
set -euo pipefail
if [[ "${KV_DIAG_TIMED:-0}" != 1 ]]; then
  export KV_DIAG_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 3600 bash "$0"
fi
KV_DIAG_ROOT=/data/code/FastWAM/audit_runs/one_pass_future_kv_diagnosis_20260924_v1
KV_DIAG_HARNESS=${KV_DIAG_ROOT}/frozen_v1
KV_DIAG_SOURCE=/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1
KV_DIAG_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
KV_DIAG_SHARED=/data/code/FastWAM/audit_runs/previous_action_refinement_20260922_v1/frozen_v1
KV_DIAG_OLD=/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1
KV_DIAG_OUTPUT=/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${KV_DIAG_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${KV_DIAG_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-kv-diag-mesa
export MPLCONFIGDIR=/tmp/fastwam-kv-diag-mpl
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${KV_DIAG_HARNESS}:${KV_DIAG_SOURCE}:${KV_DIAG_SOURCE}/src:${KV_DIAG_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
/data/code/FastWAM/.venv/bin/python "${KV_DIAG_HARNESS}/preflight.py"
mkdir "${KV_DIAG_OUTPUT}"
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-future-kv-diagnosis-v1-inductor
export TORCH_COMPILE_DEBUG=1
export TORCH_COMPILE_DEBUG_DIR="${KV_DIAG_OUTPUT}/compiler_debug"
export TORCH_LOGS=output_code
archive_compiler() {
  KV_DIAG_EXIT=$?
  trap - EXIT
  if [[ -d /tmp/fastwam-future-kv-diagnosis-v1-inductor ]]; then
    timeout 20s tar -czf "${KV_DIAG_OUTPUT}/compiler_cache.tar.gz" -C /tmp fastwam-future-kv-diagnosis-v1-inductor || true
  fi
  exit "${KV_DIAG_EXIT}"
}
trap archive_compiler EXIT
cd "${KV_DIAG_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -u "${KV_DIAG_HARNESS}/run_diagnosis.py" \
  --source "${KV_DIAG_SOURCE}" --assets "${KV_DIAG_ASSETS}" --shared "${KV_DIAG_SHARED}" \
  --historical "${KV_DIAG_OLD}" --output "${KV_DIAG_OUTPUT}" \
  2>&1 | tee "${KV_DIAG_OUTPUT}/worker.log"
