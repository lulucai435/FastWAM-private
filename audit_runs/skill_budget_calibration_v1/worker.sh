#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$run/../.." && pwd)
audit="$repo/audit_runs"
base="$audit/action_residual_acs_20261019_v1"
deps="$repo/data/robotwin_h64_assets"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LD_PRELOAD="$("$repo/.venv/bin/python" -c 'from pathlib import Path; libs=sorted(Path("/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert len(libs)==8; print(":".join(map(str,libs)))')${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export DIFFSYNTH_SKIP_DOWNLOAD=true DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export PYTHONPATH="$base:$audit/dynamic_budget_value_20261103_v1:$audit/global_dynamic_cache_20261025_v1:$audit/world_read_diagnostic_20261020_v1:$base/source/src:$deps/runtime_numpy126_v1:$deps/runtime_extra_deps_v1:$deps/runtime_deps_v1/rmbench_eval_deps"
export HF_HOME="$run/cache/gpu_hf" MPLCONFIGDIR="$run/cache/gpu_mpl"
cd "$base/source"
exec 9>"$run/scan.lock"
flock -n 9
"$repo/.venv/bin/python" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
exec "$repo/.venv/bin/python" -Bu "$run/scan.py"
