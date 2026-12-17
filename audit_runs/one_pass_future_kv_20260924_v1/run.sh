#!/usr/bin/env bash
set -euo pipefail
if [[ "${FUTURE_KV_TIMED:-0}" != 1 ]]; then
  export FUTURE_KV_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 3600 bash "$0"
fi
FUTURE_KV_ROOT=/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1
FUTURE_KV_SOURCE=${FUTURE_KV_ROOT}/source_v1
FUTURE_KV_SHARED=/data/code/FastWAM/audit_runs/previous_action_refinement_20260922_v1/frozen_v1
FUTURE_KV_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
FUTURE_KV_OUTPUT=/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1
test ! -e "${FUTURE_KV_OUTPUT}"
test -d /share/L202500128/ckpt/FastWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${FUTURE_KV_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${FUTURE_KV_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-future-kv-mesa
export MPLCONFIGDIR=/tmp/fastwam-future-kv-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-future-kv-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${FUTURE_KV_SOURCE}:${FUTURE_KV_SOURCE}/src:${FUTURE_KV_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
/data/code/FastWAM/.venv/bin/python "${FUTURE_KV_ROOT}/preflight.py"
cd "${FUTURE_KV_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -u experiments/libero/audit_one_pass_future_kv.py \
  --replay-inputs "${FUTURE_KV_SHARED}/BASELINE_REPLAY_INPUTS.json" \
  --checkpoint "${FUTURE_KV_ASSETS}/libero_uncond_2cam224.pt" \
  --stats "${FUTURE_KV_ASSETS}/libero_uncond_2cam224_dataset_stats.json" \
  --output "${FUTURE_KV_OUTPUT}" 2>&1 | tee "${FUTURE_KV_ROOT}/worker.log"
