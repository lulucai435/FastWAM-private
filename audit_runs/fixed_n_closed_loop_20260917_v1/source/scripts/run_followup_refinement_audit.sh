#!/usr/bin/env bash
set -euo pipefail

# The first argument is a frozen, manifest-verified source snapshot on AFS.
FOLLOWUP_SOURCE="${1:?source snapshot required}"
FOLLOWUP_OUTPUT="${2:?unique output root required}"
FOLLOWUP_PILOT="${3:?completed pilot input required}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="${FOLLOWUP_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="/data/ckpt/FastWAM/models"
export DIFFSYNTH_DOWNLOAD_SOURCE="modelscope"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-mesa-cache"
export TOKENIZERS_PARALLELISM="false"
export MPLCONFIGDIR="/tmp/fastwam-matplotlib"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONNOUSERSITE="1"
export OMP_NUM_THREADS="8"
export PYTHONPATH="${FOLLOWUP_SOURCE}:${FOLLOWUP_SOURCE}/src:${FOLLOWUP_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
export FASTWAM_SOURCE_COMMIT="7faa71108368fbb3b6885649f112af607427a2d4"
cd "${FOLLOWUP_SOURCE}"
/data/code/FastWAM/.venv/bin/python scripts/snapshot_refinement_source.py --verify "${FOLLOWUP_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
mkdir -p "${FOLLOWUP_OUTPUT}"
/data/code/FastWAM/.venv/bin/python -u experiments/libero/followup_refinement_audit.py \
  --pilot "${FOLLOWUP_PILOT}" --output "${FOLLOWUP_OUTPUT}" 2>&1 | tee "${FOLLOWUP_OUTPUT}/run.log"
test -s "${FOLLOWUP_OUTPUT}/RAW_COMPLETE.json"
