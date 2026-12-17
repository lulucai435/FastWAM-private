#!/usr/bin/env bash
set -euo pipefail

E16_SOURCE="${1:?immutable collection source required}"
E16_ASSETS="${2:?verified released assets required}"
E16_SMOKE="${3:?passed v2 implementation smoke output required}"
E16_OUTPUT="${4:?unique output root required}"
E16_PHASE="${5:?pilot or full required}"
E16_PILOT="${6:-}"
E16_PYTHON="/data/code/FastWAM/.venv/bin/python"

case "${E16_PHASE}" in
  pilot) E16_LIMIT=3600 ;;
  full) E16_LIMIT=14400 ;;
  *) echo "Expected pilot or full" >&2; exit 2 ;;
esac
if [[ -e "${E16_OUTPUT}" ]]; then
  echo "Refusing to overwrite prior attempt: ${E16_OUTPUT}" >&2
  exit 2
fi
if [[ "${E16_PHASE}" == full && -z "${E16_PILOT}" ]]; then
  echo "Full phase requires completed E16 pilot output" >&2
  exit 2
fi

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${E16_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${E16_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-e16-mesa
export MPLCONFIGDIR=/tmp/fastwam-e16-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-e16-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export PYTHONPATH="${E16_SOURCE}:${E16_SOURCE}/src:${E16_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
E16_PILOT_ARGS=()
if [[ -n "${E16_PILOT}" ]]; then
  E16_PILOT_ARGS=(--pilot "${E16_PILOT}")
fi
cd "${E16_SOURCE}"
exec timeout --signal=TERM --kill-after=30s "${E16_LIMIT}" "${E16_PYTHON}" -u \
  experiments/libero/run_future_prior_pipeline.py \
  --source "${E16_SOURCE}" --assets "${E16_ASSETS}" --smoke "${E16_SMOKE}" \
  --output "${E16_OUTPUT}" --phase "${E16_PHASE}" "${E16_PILOT_ARGS[@]}"
