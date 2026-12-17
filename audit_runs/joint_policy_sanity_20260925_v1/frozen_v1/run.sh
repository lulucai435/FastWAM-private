#!/usr/bin/env bash
set -euo pipefail
if [[ "${JOINT_SANITY_TIMED:-0}" != 1 ]]; then
  export JOINT_SANITY_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 10800 bash "$0"
fi
JOINT_SANITY_ROOT=/data/code/FastWAM/audit_runs/joint_policy_sanity_20260925_v1/frozen_v1
JOINT_SANITY_SOURCE=/data/code/FastWAM/audit_runs/one_pass_future_kv_20260924_v1/source_v1
JOINT_SANITY_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
JOINT_SANITY_OUTPUT=/data/ckpt/FastWAM/audits/20260925_joint_policy_sanity_v1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${JOINT_SANITY_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${JOINT_SANITY_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-joint-sanity-mesa
export MPLCONFIGDIR=/tmp/fastwam-joint-sanity-mpl
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${JOINT_SANITY_ROOT}:${JOINT_SANITY_SOURCE}:${JOINT_SANITY_SOURCE}/src:${JOINT_SANITY_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
test ! -e "${JOINT_SANITY_OUTPUT}"
/data/code/FastWAM/.venv/bin/python "${JOINT_SANITY_ROOT}/preflight.py"
mkdir "${JOINT_SANITY_OUTPUT}"
cd "${JOINT_SANITY_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
for JOINT_SANITY_METHOD in baseline joint; do
  export TORCHINDUCTOR_CACHE_DIR="/tmp/fastwam-joint-sanity-v1-${JOINT_SANITY_METHOD}"
  /data/code/FastWAM/.venv/bin/python -u "${JOINT_SANITY_ROOT}/run_method.py" \
    --method "${JOINT_SANITY_METHOD}" --output "${JOINT_SANITY_OUTPUT}/${JOINT_SANITY_METHOD}" \
    2>&1 | tee "${JOINT_SANITY_OUTPUT}/${JOINT_SANITY_METHOD}.log"
done
/data/code/FastWAM/.venv/bin/python "${JOINT_SANITY_ROOT}/finalize.py" --output "${JOINT_SANITY_OUTPUT}"
