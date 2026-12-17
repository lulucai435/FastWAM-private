#!/usr/bin/env bash
set -euo pipefail
C0_SOURCE="${1:?immutable C0 source required}"
C0_ASSETS="${2:?released assets required}"
C0_SMOKE="${3:?passed v2 implementation smoke required}"
C0_E16_SOURCE="${4:?unchanged reviewed E16 source required}"
C0_OUTPUT="${5:?unique output required}"
C0_PHASE="${6:?pilot or full required}"
C0_PILOT="${7:-}"
case "${C0_PHASE}" in
  pilot) C0_LIMIT=3600 ;;
  full) C0_LIMIT=14400 ;;
  *) echo "Expected pilot or full" >&2; exit 2 ;;
esac
if [[ -e "${C0_OUTPUT}" ]]; then
  echo "Refusing to overwrite existing attempt: ${C0_OUTPUT}" >&2
  exit 2
fi
if [[ "${C0_PHASE}" == full && -z "${C0_PILOT}" ]]; then
  echo "Full C0 requires a passed C0 pilot" >&2
  exit 2
fi
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${C0_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${C0_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-e12-mesa
export MPLCONFIGDIR=/tmp/fastwam-e12-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-e12-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${C0_SOURCE}:${C0_SOURCE}/src:${C0_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
C0_PILOT_ARGS=()
if [[ -n "${C0_PILOT}" ]]; then C0_PILOT_ARGS=(--pilot "${C0_PILOT}"); fi
cd "${C0_SOURCE}"
exec timeout --signal=TERM --kill-after=30s "${C0_LIMIT}" /data/code/FastWAM/.venv/bin/python -u \
  experiments/libero/run_future_prior_e12_pipeline.py \
  --source "${C0_SOURCE}" --assets "${C0_ASSETS}" --smoke "${C0_SMOKE}" \
  --e16-source "${C0_E16_SOURCE}" --output "${C0_OUTPUT}" --phase "${C0_PHASE}" "${C0_PILOT_ARGS[@]}"
