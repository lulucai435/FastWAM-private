#!/usr/bin/env bash
set -euo pipefail

AUDIT_SOURCE="${1:?frozen source snapshot required}"
AUDIT_OUTPUT="${2:?unique scalar-audit output required}"
PILOT_ROOT="${3:?pilot root required}"
EXPANSION_ROOT="${4:?expansion root required}"
LABEL_CSV="${5:?existing Experiment-C label CSV required}"
PREVIOUS_ACTION_FEATURES="${6:?completed first-Action feature root required}"

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="${AUDIT_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="/data/ckpt/FastWAM/models"
export DIFFSYNTH_DOWNLOAD_SOURCE="modelscope"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-mesa-cache"
export TOKENIZERS_PARALLELISM="false"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONNOUSERSITE="1"
export OMP_NUM_THREADS="8"
export PYTHONPATH="${AUDIT_SOURCE}:${AUDIT_SOURCE}/src:${AUDIT_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
export FASTWAM_SOURCE_COMMIT="7faa71108368fbb3b6885649f112af607427a2d4"

cd "${AUDIT_SOURCE}"
mkdir -p "${AUDIT_OUTPUT}"
exec > >(tee "${AUDIT_OUTPUT}/bootstrap.log") 2>&1
/data/code/FastWAM/.venv/bin/python scripts/snapshot_refinement_source.py --verify "${AUDIT_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,uuid --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv || true
AUDIT_GPU_FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if [[ ! "${AUDIT_GPU_FREE_MIB}" =~ ^[0-9]+$ ]] || (( AUDIT_GPU_FREE_MIB < 60000 )); then
  echo "Refusing model load: expected at least 60000 MiB free, got ${AUDIT_GPU_FREE_MIB:-unparseable} MiB" >&2
  exit 75
fi
/data/code/FastWAM/.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
/data/code/FastWAM/.venv/bin/python -u experiments/libero/extract_first_step_scalar_audit.py \
  --pilot "${PILOT_ROOT}" \
  --expansion "${EXPANSION_ROOT}" \
  --labels "${LABEL_CSV}" \
  --previous-action-features "${PREVIOUS_ACTION_FEATURES}" \
  --output "${AUDIT_OUTPUT}" 2>&1 | tee "${AUDIT_OUTPUT}/run.log"
test -s "${AUDIT_OUTPUT}/PREFLIGHT_COMPLETE.json"
test -s "${AUDIT_OUTPUT}/RAW_COMPLETE.json"

