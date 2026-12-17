#!/usr/bin/env bash
set -euo pipefail

PROBE_SOURCE="${1:?immutable source snapshot required}"
PROBE_INPUTS="${2:?staged single-state inputs required}"
PROBE_ASSETS="${3:?verified released model assets required}"
PROBE_OUTPUT="${4:?unique output directory required}"
PROBE_REFERENCE_SOURCE="${5:-}"
PROBE_PYTHON="/data/code/FastWAM/.venv/bin/python"

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${PROBE_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${PROBE_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-future-probe-mesa"
export MPLCONFIGDIR="/tmp/fastwam-future-probe-mpl"
export TORCHINDUCTOR_CACHE_DIR="/tmp/fastwam-future-probe-inductor"
export TOKENIZERS_PARALLELISM="false"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONNOUSERSITE="1"
export OMP_NUM_THREADS="8"
export PYTHONPATH="${PROBE_SOURCE}/src:${PROBE_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"

if [[ -e "${PROBE_OUTPUT}" ]]; then
  echo "Refusing to overwrite an existing attempt: ${PROBE_OUTPUT}" >&2
  exit 2
fi
mkdir -p "${PROBE_OUTPUT}"
exec > >(tee "${PROBE_OUTPUT}/bootstrap.log") 2>&1
cd "${PROBE_SOURCE}"
"${PROBE_PYTHON}" scripts/snapshot_refinement_source.py --verify "${PROBE_SOURCE}"
"${PROBE_PYTHON}" experiments/libero/prepare_future_probe_validation.py --verify "${PROBE_INPUTS}"
cp SOURCE_MANIFEST.json "${PROBE_OUTPUT}/SOURCE_MANIFEST.json"
cp "${PROBE_INPUTS}/INPUT_MANIFEST.json" "${PROBE_OUTPUT}/INPUT_MANIFEST.json"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,uuid --format=csv
PROBE_FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if [[ ! "${PROBE_FREE_MIB}" =~ ^[0-9]+$ ]] || (( PROBE_FREE_MIB < 60000 )); then
  echo "Expected at least 60000 MiB free; got ${PROBE_FREE_MIB}" >&2
  exit 75
fi
"${PROBE_PYTHON}" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
PROBE_REFERENCE_ARGS=()
if [[ -n "${PROBE_REFERENCE_SOURCE}" ]]; then
  "${PROBE_PYTHON}" -u experiments/libero/reference_future_probe_actions.py \
    --source "${PROBE_REFERENCE_SOURCE}" \
    --state "${PROBE_INPUTS}/state.json" \
    --checkpoint "${PROBE_ASSETS}/libero_uncond_2cam224.pt" \
    --stats "${PROBE_ASSETS}/libero_uncond_2cam224_dataset_stats.json" \
    --output "${PROBE_OUTPUT}/frozen_reference"
  PROBE_REFERENCE_ARGS=(--reference-actions "${PROBE_OUTPUT}/frozen_reference/REFERENCE_ACTIONS.json")
fi
"${PROBE_PYTHON}" -u experiments/libero/validate_future_prior_probe.py \
  --state "${PROBE_INPUTS}/state.json" \
  --checkpoint "${PROBE_ASSETS}/libero_uncond_2cam224.pt" \
  --stats "${PROBE_ASSETS}/libero_uncond_2cam224_dataset_stats.json" \
  --output "${PROBE_OUTPUT}" "${PROBE_REFERENCE_ARGS[@]}"
test -s "${PROBE_OUTPUT}/GPU_SMOKE_COMPLETE.json"
