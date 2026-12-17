#!/usr/bin/env bash
set -euo pipefail
bench_dir=/data/code/FastWAM/audit_runs/matched_full300_fixed68_20261203_v1
base_dir=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
audit_dir=/data/code/FastWAM/audit_runs
deps=/data/code/FastWAM/data/robotwin_h64_assets
mkdir -p "$bench_dir/logs"
exec > >(tee -a "$bench_dir/logs/worker.log") 2>&1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$(/data/code/FastWAM/.venv/bin/python -c 'from pathlib import Path; libs=sorted(Path("/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert len(libs)==8; print(":".join(map(str,libs)))')${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export DIFFSYNTH_SKIP_DOWNLOAD=true DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$base_dir:$audit_dir/video_refresh_20261021_v1:$audit_dir/world_action_value_probe_20261108_v2:$audit_dir/dynamic_budget_value_20261103_v1:$audit_dir/global_dynamic_cache_20261025_v1:$audit_dir/world_read_diagnostic_20261020_v1:$base_dir/source/src:$deps/runtime_numpy126_v1:$deps/runtime_extra_deps_v1:$deps/runtime_deps_v1/rmbench_eval_deps"
export HF_HOME="/tmp/fastwam_matched_hf" MPLCONFIGDIR="/tmp/fastwam_matched_mpl"
export TORCHINDUCTOR_CACHE_DIR="$bench_dir/cache/inductor" TRITON_CACHE_DIR="$bench_dir/cache/triton"
cd "$base_dir/source"
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.backends.cudnn.version()==90701'
exec /data/code/FastWAM/.venv/bin/python -B -u "$bench_dir/bench.py"
