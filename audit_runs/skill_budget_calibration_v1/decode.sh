#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$run/../.." && pwd)
audit="$repo/audit_runs"
deps="$repo/data/robotwin_h64_assets"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export HF_HOME="$run/cache/hf" XDG_CACHE_HOME="$run/cache/xdg" MPLCONFIGDIR="$run/cache/mpl"
export PYTHONPATH="$audit/task_terminal97_all50_20261125_v1:$audit/action_residual_acs_20261019_v1/source/src:$deps/runtime_numpy126_v1:$deps/runtime_extra_deps_v1:$deps/runtime_deps_v1/rmbench_eval_deps:$deps/runtime_deps_v1/curobo-v0.7.8/src"
exec "$repo/.venv/bin/python" -Bu "$run/decode_validation.py"
