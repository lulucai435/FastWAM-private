#!/usr/bin/env bash
set -euo pipefail
PERF_ROOT=/data/code/FastWAM/audit_runs/inference_breakdown_20261015_v1
export PERF_ATTEMPT="$1"
mkdir -p "$PERF_ROOT/attempts/$PERF_ATTEMPT"
exec > "$PERF_ROOT/attempts/$PERF_ATTEMPT/worker.log" 2>&1
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export HF_HOME="$(mktemp -d /tmp/inference-profile-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/inference-profile-mpl.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
PERF_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$PERF_ROOT:$PERF_ROOT/source/src:$PERF_DEPS/runtime_numpy126_v1:$PERF_DEPS/runtime_extra_deps_v1:$PERF_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$PERF_ROOT/source"
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0), flush=True)'
python -u "$PERF_ROOT/profile_inference.py"
