#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="/data/code/FastWAM/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="/data/ckpt/FastWAM/models"
export DIFFSYNTH_SKIP_DOWNLOAD="true"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export MESA_SHADER_CACHE_DIR="/tmp/fastwam-phase3-mesa"
export MPLCONFIGDIR="/tmp/fastwam-phase3-mpl"
export TOKENIZERS_PARALLELISM="false"

RUNTIME_ROOT="/data/code/FastWAM"
PROJECT_ROOT="${FASTWAM_PROJECT_ROOT:?FASTWAM_PROJECT_ROOT must be set}"
OUTPUT_ROOT="${FASTWAM_PHASE3_OUTPUT:?FASTWAM_PHASE3_OUTPUT must be set}"
PYTHON_BIN="${RUNTIME_ROOT}/.venv/bin/python"
CHECKPOINT="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224.pt"
DATASET_STATS="/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
BASELINE_ROOT="/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10"
PREFLIGHT_ROOT="${OUTPUT_ROOT}/preflight"
ADAPTIVE_ROOT="${OUTPUT_ROOT}/adaptive"
REPORT_ROOT="${OUTPUT_ROOT}/closed_loop_adaptive"

export PYTHONPATH="${RUNTIME_ROOT}/third_party/LIBERO:${PROJECT_ROOT}/src:${PROJECT_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUTPUT_ROOT}"
exec > >(tee -a "${OUTPUT_ROOT}/run.log") 2>&1
cd "${PROJECT_ROOT}"

cp SOURCE_MANIFEST.json "${OUTPUT_ROOT}/SOURCE_MANIFEST.json"
"${PYTHON_BIN}" scripts/snapshot_refinement_source.py --verify "${PROJECT_ROOT}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

run_adaptive() {
  local task_file="$1"
  local trials="$2"
  local output="$3"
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
    EVALUATION.num_inference_steps=10 \
    EVALUATION.compile_action_infer=false \
    EVALUATION.output_dir="${output}" \
    AUDIT.enabled=false \
    ORACLE_DYNAMIC_N.enabled=false \
    ADAPTIVE_INTEGRATION.enabled=true \
    ADAPTIVE_INTEGRATION.atol=0.001 \
    ADAPTIVE_INTEGRATION.rtol=0.01 \
    ADAPTIVE_INTEGRATION.rho_max=4.0 \
    MULTIRUN.task_file="${task_file}" \
    MULTIRUN.num_gpus=1
}

run_adaptive "${PROJECT_ROOT}/experiments/libero/adaptive_closed_loop_preflight_tasks.csv" 1 "${PREFLIGHT_ROOT}"
"${PYTHON_BIN}" -c 'import json,os,pathlib; root=pathlib.Path(os.environ["FASTWAM_PHASE3_OUTPUT"])/"preflight"; paths=sorted((root/"adaptive_closed_loop/episodes").glob("*.json")); assert len(paths)==4; episodes=[json.loads(p.read_text()) for p in paths]; assert {e["suite_name"] for e in episodes}=={"libero_10","libero_goal","libero_object","libero_spatial"}; assert all(e["num_plans"]>0 and e["total_action_dit_nfe"]>0 for e in episodes); assert all(all(r["adaptive_nfe"]<64 for r in e["replans"]) for e in episodes); durations=[json.loads(p.read_text())["duration"] for p in root.glob("*/gpu*_task*_results.json")]; projected=sum(durations)*9; assert projected<7200,(projected,"projected full run exceeds two hours"); print("PHASE3_PREFLIGHT_OK", "episodes=4", "projected_full_seconds=", projected)'

run_adaptive "${PROJECT_ROOT}/experiments/libero/oracle_dynamic_n_tasks.csv" 3 "${ADAPTIVE_ROOT}"
"${PYTHON_BIN}" experiments/libero/analyze_adaptive_closed_loop.py \
  --baseline "${BASELINE_ROOT}" \
  --adaptive "${ADAPTIVE_ROOT}" \
  --output "${REPORT_ROOT}"
"${PYTHON_BIN}" experiments/libero/verify_adaptive_closed_loop.py \
  --baseline "${BASELINE_ROOT}" \
  --adaptive "${ADAPTIVE_ROOT}" \
  --report "${REPORT_ROOT}"
test -s "${REPORT_ROOT}/VERIFICATION.json"
printf '%s\n' "PHASE3_COMPLETE ${REPORT_ROOT}"
