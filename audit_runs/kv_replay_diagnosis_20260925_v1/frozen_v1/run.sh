#!/usr/bin/env bash
set -euo pipefail
if [[ "${KV_REPLAY_DIAG_TIMED:-0}" != 1 ]]; then
  export KV_REPLAY_DIAG_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 3600 bash "$0"
fi
KV_REPLAY_DIAG_ROOT=/data/code/FastWAM/audit_runs/kv_replay_diagnosis_20260925_v1/frozen_v1
KV_REPLAY_DIAG_PREVIOUS=/data/code/FastWAM/audit_runs/future_kv_reliability_20260925_v1/frozen_v2
KV_REPLAY_DIAG_SOURCE=/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1
KV_REPLAY_DIAG_OUTPUT=/data/ckpt/FastWAM/audits/20260925_kv_replay_diagnosis_v1
test ! -e "${KV_REPLAY_DIAG_OUTPUT}"
test -d /share/L202500128/ckpt/FastWAM
mkdir "${KV_REPLAY_DIAG_OUTPUT}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${KV_REPLAY_DIAG_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${KV_REPLAY_DIAG_ROOT}:${KV_REPLAY_DIAG_PREVIOUS}:${KV_REPLAY_DIAG_SOURCE}:${KV_REPLAY_DIAG_SOURCE}/src:${KV_REPLAY_DIAG_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${KV_REPLAY_DIAG_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
for KV_REPLAY_DIAG_REPLICATE in 0 1; do
  for KV_REPLAY_DIAG_ORDER in recovery historical; do
    KV_REPLAY_DIAG_TMP=$(mktemp -d /tmp/fastwam-kv-replay-XXXXXX)
    export TORCHINDUCTOR_CACHE_DIR="${KV_REPLAY_DIAG_TMP}/inductor"
    export TRITON_CACHE_DIR="${KV_REPLAY_DIAG_TMP}/triton"
    export MESA_SHADER_CACHE_DIR="${KV_REPLAY_DIAG_TMP}/mesa"
    export MPLCONFIGDIR="${KV_REPLAY_DIAG_TMP}/mpl"
    /data/code/FastWAM/.venv/bin/python -u "${KV_REPLAY_DIAG_ROOT}/case_worker.py" \
      --order "${KV_REPLAY_DIAG_ORDER}" --replicate "${KV_REPLAY_DIAG_REPLICATE}" \
      --output "${KV_REPLAY_DIAG_OUTPUT}/${KV_REPLAY_DIAG_ORDER}_${KV_REPLAY_DIAG_REPLICATE}" \
      2>&1 | tee "${KV_REPLAY_DIAG_ROOT}/../${KV_REPLAY_DIAG_ORDER}_${KV_REPLAY_DIAG_REPLICATE}.log"
  done
done
