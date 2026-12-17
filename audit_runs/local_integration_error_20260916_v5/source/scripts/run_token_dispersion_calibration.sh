#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH=/data/code/FastWAM/configs/libero_runtime
export DIFFSYNTH_MODEL_BASE_PATH=/data/ckpt/FastWAM/models
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-dispersion-mesa
export MPLCONFIGDIR=/tmp/fastwam-dispersion-mpl
export TOKENIZERS_PARALLELISM=false

PROJECT_ROOT="${FASTWAM_PROJECT_ROOT:?Frozen source required}"
OUTPUT="${FASTWAM_CALIBRATION_OUTPUT:?Unique output required}"
ORACLE=/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/oracle_delta_001
PYTHON_BIN=/data/code/FastWAM/.venv/bin/python
export PYTHONPATH="/data/code/FastWAM/third_party/LIBERO:${PROJECT_ROOT}/src:${PROJECT_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT}"
exec > >(tee -a "${OUTPUT}/run.log") 2>&1
cp "${PROJECT_ROOT}/SOURCE_MANIFEST.json" "${OUTPUT}/SOURCE_MANIFEST.json"
"${PYTHON_BIN}" scripts/snapshot_refinement_source.py --verify "${PROJECT_ROOT}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

# Resume uses the same verified preflight metadata: no repeat oracle sweep or
# repeat logical first-forward is required for the four preflight states.
"${PYTHON_BIN}" experiments/libero/extract_oracle_token_dispersion.py \
  --oracle "${ORACLE}" --output "${OUTPUT}/raw" --preflight-only
test -s "${OUTPUT}/raw/PREFLIGHT_COMPLETE.json"
"${PYTHON_BIN}" experiments/libero/extract_oracle_token_dispersion.py \
  --oracle "${ORACLE}" --output "${OUTPUT}/raw"
"${PYTHON_BIN}" experiments/libero/calibrate_token_dispersion.py \
  --states "${OUTPUT}/raw/states.csv" --output "${OUTPUT}/analysis"
"${PYTHON_BIN}" experiments/libero/verify_token_dispersion_calibration.py \
  --raw "${OUTPUT}/raw" --analysis "${OUTPUT}/analysis"
"${PYTHON_BIN}" experiments/libero/report_token_dispersion_calibration.py \
  --analysis "${OUTPUT}/analysis"
test -s "${OUTPUT}/analysis/REPORT.md"
printf '%s\n' "Token dispersion offline calibration complete: ${OUTPUT}"
