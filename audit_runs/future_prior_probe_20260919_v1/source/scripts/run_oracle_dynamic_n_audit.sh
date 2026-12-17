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
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-oracle-dynamic-n-mesa"
export MPLCONFIGDIR="/tmp/fastwam-oracle-dynamic-n-mpl"
export TOKENIZERS_PARALLELISM="false"

RUNTIME_ROOT="${FASTWAM_RUNTIME_ROOT:-/data/code/FastWAM}"
PROJECT_ROOT="${FASTWAM_PROJECT_ROOT:-${RUNTIME_ROOT}}"
PYTHON_BIN="${RUNTIME_ROOT}/.venv/bin/python"
CHECKPOINT="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224.pt"
DATASET_STATS="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
TASK_FILE="${FASTWAM_TASK_FILE:-${PROJECT_ROOT}/experiments/libero/oracle_dynamic_n_tasks.csv}"
NUM_TRIALS="${FASTWAM_NUM_TRIALS:-3}"
ORACLE_DELTA="${FASTWAM_ORACLE_DELTA:-0.01}"
OUTPUT_BASE="${FASTWAM_ORACLE_OUTPUT:?FASTWAM_ORACLE_OUTPUT must be set}"
BASELINE_ROOT="${FASTWAM_BASELINE_ROOT:-${OUTPUT_BASE}/fixed_n10}"
ORACLE_ROOT="${FASTWAM_ORACLE_ROOT:-${OUTPUT_BASE}/oracle_delta_${ORACLE_DELTA//./}}"
ANALYSIS_ROOT="${OUTPUT_BASE}/analysis"
RUN_PHASE="${FASTWAM_ORACLE_PHASE:-all}"

export PYTHONPATH="${RUNTIME_ROOT}/third_party/LIBERO:${PROJECT_ROOT}/src:${PROJECT_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"

mkdir -p "${OUTPUT_BASE}"
if [[ -f "${PROJECT_ROOT}/SOURCE_MANIFEST.json" ]]; then
  cp "${PROJECT_ROOT}/SOURCE_MANIFEST.json" "${OUTPUT_BASE}/SOURCE_MANIFEST.json"
fi

test -s "${RUNTIME_ROOT}/.deps/osmesa/usr/lib/x86_64-linux-gnu/libOSMesa.so.8"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

run_mode() {
  local mode="$1"
  local output="$2"
  "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
    task=libero_uncond_2cam224_1e-4 \
    ckpt="${CHECKPOINT}" \
    EVALUATION.dataset_stats_path="${DATASET_STATS}" \
    EVALUATION.sigma_shift=5.0 \
    EVALUATION.num_trials="${NUM_TRIALS}" \
    EVALUATION.compile_action_infer=true \
    EVALUATION.output_dir="${output}" \
    AUDIT.enabled=false \
    ORACLE_DYNAMIC_N.enabled=true \
    ORACLE_DYNAMIC_N.mode="${mode}" \
    ORACLE_DYNAMIC_N.oracle_delta="${ORACLE_DELTA}" \
    ORACLE_DYNAMIC_N.n_max=10 \
    MULTIRUN.task_file="${TASK_FILE}" \
    MULTIRUN.num_gpus="${FASTWAM_NUM_GPUS:-1}"
}

if [[ "${RUN_PHASE}" == "all" || "${RUN_PHASE}" == "fixed" ]]; then
  run_mode fixed "${BASELINE_ROOT}"
fi
if [[ "${RUN_PHASE}" == "all" || "${RUN_PHASE}" == "oracle" || "${RUN_PHASE}" == "oracle-analysis" ]]; then
  run_mode oracle "${ORACLE_ROOT}"
fi
if [[ "${RUN_PHASE}" == "all" || "${RUN_PHASE}" == "analysis" || "${RUN_PHASE}" == "oracle-analysis" ]]; then
  "${PYTHON_BIN}" experiments/libero/analyze_oracle_dynamic_n_audit.py \
    --baseline "${BASELINE_ROOT}" \
    --oracle "${ORACLE_ROOT}" \
    --output "${ANALYSIS_ROOT}"
  test -s "${ANALYSIS_ROOT}/REPORT.md"
  test -s "${ANALYSIS_ROOT}/summary.json"
fi

printf '%s\n' "oracle dynamic-N audit phase ${RUN_PHASE} complete: ${OUTPUT_BASE}"
