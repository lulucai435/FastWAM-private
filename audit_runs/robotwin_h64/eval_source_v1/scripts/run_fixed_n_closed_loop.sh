#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="/data/code/FastWAM/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${FASTWAM_MODEL_BASE_PATH:-/data/ckpt/FastWAM/models}"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-fixed-n-mesa"
export MPLCONFIGDIR="/tmp/fastwam-fixed-n-mpl"
export TOKENIZERS_PARALLELISM="false"

RUNTIME_ROOT="/data/code/FastWAM"
PROJECT_ROOT="${FASTWAM_PROJECT_ROOT:?FASTWAM_PROJECT_ROOT must be set}"
OUTPUT_ROOT="${FASTWAM_FIXED_N_OUTPUT:?FASTWAM_FIXED_N_OUTPUT must be set}"
PYTHON_BIN="${RUNTIME_ROOT}/.venv/bin/python"
CHECKPOINT="${FASTWAM_CHECKPOINT:-/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224.pt}"
REFERENCE_CHECKPOINT="${FASTWAM_REFERENCE_CHECKPOINT:-${CHECKPOINT}}"
DATASET_STATS="${FASTWAM_DATASET_STATS:-/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json}"
FIXED10_ROOT="${FASTWAM_FIXED10_ROOT:-/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10}"
ADAPTIVE_ROOT="${FASTWAM_ADAPTIVE_ROOT:-/data/ckpt/FastWAM/audits/20260916_adaptive_closed_loop_v1/adaptive}"
PREFLIGHT_ROOT="${OUTPUT_ROOT}/preflight"
REPORT_ROOT="${OUTPUT_ROOT}/fixed_n_baselines"

export PYTHONPATH="${RUNTIME_ROOT}/third_party/LIBERO:${PROJECT_ROOT}/src:${PROJECT_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUTPUT_ROOT}"
exec > >(tee -a "${OUTPUT_ROOT}/run.log") 2>&1
cd "${PROJECT_ROOT}"

cp SOURCE_MANIFEST.json "${OUTPUT_ROOT}/SOURCE_MANIFEST.json"
"${PYTHON_BIN}" scripts/snapshot_refinement_source.py --verify "${PROJECT_ROOT}"
for required_input in "${CHECKPOINT}" "${REFERENCE_CHECKPOINT}" "${DATASET_STATS}" "${FIXED10_ROOT}" "${ADAPTIVE_ROOT}" "${DIFFSYNTH_MODEL_BASE_PATH}"; do
  test -e "${required_input}" || { printf 'MISSING_REQUIRED_INPUT %s\n' "${required_input}"; exit 2; }
done
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

run_fixed() {
  local n="$1"
  local task_file="$2"
  local trials="$3"
  local output="$4"
  "${PYTHON_BIN}" experiments/libero/run_libero_manager.py \
    task=libero_uncond_2cam224_1e-4 \
    ckpt="${CHECKPOINT}" \
    EVALUATION.dataset_stats_path="${DATASET_STATS}" \
    EVALUATION.sigma_shift=5.0 \
    EVALUATION.num_trials="${trials}" \
    EVALUATION.num_steps_wait=30 \
    EVALUATION.replan_steps=10 \
    EVALUATION.binarize_gripper=true \
    EVALUATION.use_action_ensembler=false \
    EVALUATION.visualize_future_video=false \
    EVALUATION.num_inference_steps="${n}" \
    EVALUATION.compile_action_infer=true \
    EVALUATION.output_dir="${output}" \
    AUDIT.enabled=false \
    ORACLE_DYNAMIC_N.enabled=true \
    ORACLE_DYNAMIC_N.mode=fixed \
    ORACLE_DYNAMIC_N.n_max="${n}" \
    ORACLE_DYNAMIC_N.save_observations=false \
    ADAPTIVE_INTEGRATION.enabled=false \
    MULTIRUN.task_file="${task_file}" \
    MULTIRUN.num_gpus=1
}

for n in 5 6 7; do
  run_fixed "${n}" \
    "${PROJECT_ROOT}/experiments/libero/fixed_n_closed_loop_preflight_tasks.csv" 1 \
    "${PREFLIGHT_ROOT}/fixed_n${n}"
  "${PYTHON_BIN}" experiments/libero/verify_fixed_n_closed_loop.py \
    --preflight-n "${n}" --preflight-root "${PREFLIGHT_ROOT}/fixed_n${n}"
done

"${PYTHON_BIN}" -c 'import json,os,pathlib; root=pathlib.Path(os.environ["FASTWAM_FIXED_N_OUTPUT"])/"preflight"; durations=[json.loads(p.read_text())["duration"] for p in root.glob("fixed_n*/*/gpu*_task*_results.json")]; assert len(durations)==3 and all(d>0 for d in durations); projected=sum(durations)*36; assert projected<10800,(projected,"projected full run exceeds three hours"); print("FIXED_N_PREFLIGHT_OK", "durations=", durations, "projected_seconds=", projected)'

for n in 5 6 7; do
  run_fixed "${n}" "${PROJECT_ROOT}/experiments/libero/oracle_dynamic_n_tasks.csv" 3 \
    "${OUTPUT_ROOT}/fixed_n${n}"
done

"${PYTHON_BIN}" experiments/libero/analyze_fixed_n_closed_loop.py \
  --fixed5 "${OUTPUT_ROOT}/fixed_n5" \
  --fixed6 "${OUTPUT_ROOT}/fixed_n6" \
  --fixed7 "${OUTPUT_ROOT}/fixed_n7" \
  --fixed10 "${FIXED10_ROOT}" \
  --adaptive "${ADAPTIVE_ROOT}" \
  --output "${REPORT_ROOT}"
"${PYTHON_BIN}" experiments/libero/verify_fixed_n_closed_loop.py \
  --fixed5 "${OUTPUT_ROOT}/fixed_n5" \
  --fixed6 "${OUTPUT_ROOT}/fixed_n6" \
  --fixed7 "${OUTPUT_ROOT}/fixed_n7" \
  --fixed10 "${FIXED10_ROOT}" \
  --adaptive "${ADAPTIVE_ROOT}" \
  --report "${REPORT_ROOT}" \
  --current-checkpoint "${CHECKPOINT}" \
  --reference-checkpoint "${REFERENCE_CHECKPOINT}"
test -s "${REPORT_ROOT}/VERIFICATION.json"
printf '%s\n' "FIXED_N_BASELINES_COMPLETE ${REPORT_ROOT}"
