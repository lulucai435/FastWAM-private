#!/usr/bin/env bash
set -euo pipefail
MODEL_SCREEN_ROOT=/data/code/FastWAM/audit_runs/world_action_model_20261107_v1
MODEL_SCREEN_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
MODEL_SCREEN_KERNEL=/data/code/FastWAM/audit_runs/world_action_refresh_20261105_v1
MODEL_SCREEN_ATTEMPT="${1:?attempt required}"
[[ "$MODEL_SCREEN_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
MODEL_SCREEN_LOG="$MODEL_SCREEN_ROOT/jobs/$MODEL_SCREEN_ATTEMPT"
mkdir -p "$MODEL_SCREEN_LOG"
exec > >(tee "$MODEL_SCREEN_LOG/worker.log") 2>&1
trap 'MODEL_SCREEN_EXIT=$?; printf "%s\n" "$MODEL_SCREEN_EXIT" > "$MODEL_SCREEN_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/world-action-model-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/world-action-model-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$MODEL_SCREEN_ROOT/cache/$MODEL_SCREEN_ATTEMPT/inductor"
export TRITON_CACHE_DIR="$MODEL_SCREEN_ROOT/cache/$MODEL_SCREEN_ATTEMPT/triton"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
MODEL_SCREEN_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$MODEL_SCREEN_ROOT:$MODEL_SCREEN_KERNEL:$MODEL_SCREEN_BASE:$MODEL_SCREEN_BASE/source/src:$MODEL_SCREEN_DEPS/runtime_numpy126_v1:$MODEL_SCREEN_DEPS/runtime_extra_deps_v1:$MODEL_SCREEN_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$MODEL_SCREEN_BASE/source"
python "$MODEL_SCREEN_ROOT/seal.py" --check
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'
python -u "$MODEL_SCREEN_ROOT/run_experiment.py" --attempt "$MODEL_SCREEN_ATTEMPT"
