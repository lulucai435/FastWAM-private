#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
export LIBERO_CONFIG_PATH="/data/code/FastWAM/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="/data/ckpt/FastWAM/models"
export DIFFSYNTH_DOWNLOAD_SOURCE="modelscope"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-mesa-cache"
export TOKENIZERS_PARALLELISM="false"
export MPLCONFIGDIR="/tmp/fastwam-matplotlib"

PROJECT_ROOT="/data/code/FastWAM"
export PYTHONPATH="${PROJECT_ROOT}/third_party/LIBERO:${PROJECT_ROOT}/src:${PROJECT_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
CHECKPOINT="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224.pt"
DATASET_STATS="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
TASK_FILE="${PROJECT_ROOT}/experiments/libero/adaptive_refinement_tasks.txt"
OUTPUT_ROOT="${FASTWAM_AUDIT_OUTPUT:?FASTWAM_AUDIT_OUTPUT must be set}"
ANALYSIS_ROOT="${OUTPUT_ROOT}/analysis"

cd "${PROJECT_ROOT}"

test -s "${PROJECT_ROOT}/.deps/osmesa/usr/lib/x86_64-linux-gnu/libOSMesa.so.8"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PYTHON_BIN}" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print(torch.__version__, torch.cuda.get_device_name(0))
PY

"${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt="${CHECKPOINT}" \
  EVALUATION.dataset_stats_path="${DATASET_STATS}" \
  EVALUATION.sigma_shift=5.0 \
  EVALUATION.num_trials=3 \
  EVALUATION.compile_action_infer=true \
  EVALUATION.output_dir="${OUTPUT_ROOT}" \
  AUDIT.enabled=true \
  AUDIT.oracle_stride=1 \
  AUDIT.max_oracle_replans_per_episode=8 \
  MULTIRUN.task_file="${TASK_FILE}" \
  MULTIRUN.num_gpus=1

"${PYTHON_BIN}" experiments/libero/analyze_adaptive_refinement_audit.py \
  --input "${OUTPUT_ROOT}" \
  --output "${ANALYSIS_ROOT}" \
  --tolerance 0.01 \
  --selected-nfe 2 \
  --selected-warm-sigma 0.75

test -s "${ANALYSIS_ROOT}/REPORT.md"
test -s "${ANALYSIS_ROOT}/summary.json"
printf '%s\n' "audit complete: ${OUTPUT_ROOT}"
