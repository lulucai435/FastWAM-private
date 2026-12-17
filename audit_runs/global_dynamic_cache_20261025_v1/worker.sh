#!/usr/bin/env bash
set -euo pipefail
AUDIT_ROOT=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
AUDIT_SOURCE=/data/code/FastWAM/audit_runs/dynamic_cache_budget_20261025_v1
export AUDIT_GROUP="${1:?development/test required}"
case "$AUDIT_GROUP" in development|test) ;; *) exit 2 ;; esac
AUDIT_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
AUDIT_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
AUDIT_ID="$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$AUDIT_ROOT/jobs/$AUDIT_GROUP/logs"
exec > >(tee "$AUDIT_ROOT/jobs/$AUDIT_GROUP/logs/$AUDIT_ID.log") 2>&1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AUDIT_CUDNN_LIB=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
test -f "$AUDIT_CUDNN_LIB/libcudnn_graph.so.9"
export LD_LIBRARY_PATH="$AUDIT_CUDNN_LIB:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/dynamic-budget-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/dynamic-budget-mpl.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
AUDIT_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$AUDIT_ROOT:$AUDIT_SOURCE:$AUDIT_VIDEO:$AUDIT_BASE:$AUDIT_BASE/source/src:$AUDIT_DEPS/runtime_numpy126_v1:$AUDIT_DEPS/runtime_extra_deps_v1:$AUDIT_DEPS/runtime_deps_v1/rmbench_eval_deps"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/dynamic-budget-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/dynamic-budget-triton.XXXXXX)"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$AUDIT_BASE/source"
python -c 'from common import verify; verify(); print("MANIFEST_VERIFIED")'
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'
python -u "$AUDIT_ROOT/orchestrate.py"
