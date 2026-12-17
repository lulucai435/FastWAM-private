#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
AUDITS=/data/code/FastWAM/audit_runs
BASE="$AUDITS/action_residual_acs_20261019_v1"
DEPS=/data/code/FastWAM/data/robotwin_h64_assets
VENV=/data/code/FastWAM/.venv
mkdir -p "$ROOT/jobs"
exec 9>>"$ROOT/jobs/worker.lock"
flock -n 9
exec > >(tee -a "$ROOT/jobs/worker.log") 2>&1
trap 'echo "$?" > "$ROOT/jobs/EXIT_CODE"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDNN="$("$VENV/bin/python" -c 'from pathlib import Path; libs=sorted(Path("/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert len(libs)==8; print(":".join(map(str,libs)))')"
export LD_PRELOAD="$CUDNN:/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export PYTHONPATH="$BASE:$BASE/source/src:$DEPS/runtime_numpy126_v1:$DEPS/runtime_extra_deps_v1:$DEPS/runtime_deps_v1/rmbench_eval_deps"
export XDG_CACHE_HOME="$ROOT/jobs/cache" HF_HOME="$ROOT/jobs/cache/hf"
export PATH="$VENV/bin:$PATH"
cd "$BASE/source"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
python -c 'import torch; print("CUDA_READY", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.backends.cudnn.version())'
python -Bu "$ROOT/experiment.py"
