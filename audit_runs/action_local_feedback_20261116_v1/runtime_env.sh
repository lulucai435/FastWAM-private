#!/usr/bin/env bash
set -euo pipefail
LOCAL_FEEDBACK_ROOT=/data/code/FastWAM/audit_runs/action_local_feedback_20261116_v1
LOCAL_FEEDBACK_AUDITS=/data/code/FastWAM/audit_runs
LOCAL_FEEDBACK_BASE="$LOCAL_FEEDBACK_AUDITS/action_residual_acs_20261019_v1"
LOCAL_FEEDBACK_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
source "$LOCAL_FEEDBACK_DEPS/nvidia_graphics_580_95_05_local_v1/env.sh"
# Use the host libcuda for CUDA803, retaining matched graphics libraries.
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LOCAL_FEEDBACK_CUDNN=$( /data/code/FastWAM/.venv/bin/python -c 'from pathlib import Path; p=sorted(Path("/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert len(p)==8; print(":".join(map(str,p)))' )
export LD_PRELOAD="$LOCAL_FEEDBACK_CUDNN:/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=2
export PYTHONPATH="$LOCAL_FEEDBACK_ROOT:$LOCAL_FEEDBACK_AUDITS/cluster_budget_validation_20261115_v1:$LOCAL_FEEDBACK_AUDITS/world_action_temporal_20261110_v1:$LOCAL_FEEDBACK_AUDITS/world_action_value_probe_20261108_v2:$LOCAL_FEEDBACK_BASE:$LOCAL_FEEDBACK_AUDITS/dynamic_budget_value_20261103_v1:$LOCAL_FEEDBACK_AUDITS/global_dynamic_cache_20261025_v1:$LOCAL_FEEDBACK_AUDITS/world_read_diagnostic_20261020_v1:$LOCAL_FEEDBACK_AUDITS/video_refresh_20261021_v1:$LOCAL_FEEDBACK_BASE/source/src:$LOCAL_FEEDBACK_DEPS/runtime_numpy126_v1:$LOCAL_FEEDBACK_DEPS/runtime_extra_deps_v1:$LOCAL_FEEDBACK_DEPS/runtime_deps_v1/rmbench_eval_deps:$LOCAL_FEEDBACK_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export XDG_CACHE_HOME="$LOCAL_FEEDBACK_ROOT/cache/xdg"
export HF_HOME="$LOCAL_FEEDBACK_ROOT/cache/hf"
export MPLCONFIGDIR="$LOCAL_FEEDBACK_ROOT/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_FEEDBACK_ROOT/cache/inductor"
export TRITON_CACHE_DIR="$LOCAL_FEEDBACK_ROOT/cache/triton"
export TORCH_EXTENSIONS_DIR=/data/code/FastWAM/audit_runs/world_action_temporal_20261110_v1/cache/torch_extensions
export CUDA_CACHE_PATH="$LOCAL_FEEDBACK_ROOT/cache/cuda"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
exec /data/code/FastWAM/.venv/bin/python -B "$@"
