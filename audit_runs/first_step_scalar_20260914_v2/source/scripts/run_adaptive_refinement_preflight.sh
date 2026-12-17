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
OUTPUT_ROOT="${FASTWAM_PREFLIGHT_OUTPUT:?FASTWAM_PREFLIGHT_OUTPUT must be set}"

cd "${PROJECT_ROOT}"

nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
printf '%s\n' "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES}"
"${PYTHON_BIN}" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda count:", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print("cuda device:", torch.cuda.get_device_name(0))
PY

"${PYTHON_BIN}" - <<'PY'
from pathlib import Path

import torch
from libero.libero import benchmark, get_libero_path
from experiments.libero.libero_utils import get_libero_env

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
initial_states = torch.load(
    Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
    weights_only=False,
)
env, _ = get_libero_env(task, resolution=256, seed=42)
try:
    env.reset()
    observation = env.set_init_state(initial_states[0])
    print("Offscreen-render smoke:", observation["agentview_image"].shape)
finally:
    env.close()
PY

test -s "${CHECKPOINT}"
test -s "${DATASET_STATS}"
test -s "${PROJECT_ROOT}/.deps/osmesa/usr/lib/x86_64-linux-gnu/libOSMesa.so.8"
test -s "${DIFFSYNTH_MODEL_BASE_PATH}/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
test -s "${DIFFSYNTH_MODEL_BASE_PATH}/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
test -s "${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json"

"${PYTHON_BIN}" -m pytest -q tests/test_adaptive_refinement_audit.py

"${PYTHON_BIN}" experiments/libero/eval_libero_single.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt="${CHECKPOINT}" \
  EVALUATION.dataset_stats_path="${DATASET_STATS}" \
  EVALUATION.sigma_shift=5.0 \
  EVALUATION.task_suite_name=libero_spatial \
  EVALUATION.task_id=0 \
  EVALUATION.num_trials=1 \
  EVALUATION.compile_action_infer=true \
  EVALUATION.output_dir="${OUTPUT_ROOT}" \
  AUDIT.enabled=false

test -s "${OUTPUT_ROOT}/libero_spatial/gpu0_task0_results.json"
printf '%s\n' "preflight complete: ${OUTPUT_ROOT}"
