#!/usr/bin/env bash
set -euo pipefail
QUALITY_ROOT=/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2
export ROLLOUT_ATTEMPT="${1:?attempt required}"
[[ "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
QUALITY_LOG="$QUALITY_ROOT/jobs/$ROLLOUT_ATTEMPT"
mkdir -p "$QUALITY_LOG"
exec > >(tee -a "$QUALITY_LOG/worker.log") 2>&1
trap 'QUALITY_EXIT=$?; printf "%s\n" "$QUALITY_EXIT" > "$QUALITY_LOG/exit_code.txt"' EXIT
exec 9>"$QUALITY_ROOT/jobs/worker.lock"
flock -n 9 || { echo 'Another worker owns this experiment'; exit 1; }
source /data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh
# Always prefer the host driver over CUDA compatibility libraries (error803).
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/quality-v2-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/quality-v2-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$QUALITY_ROOT/cache/inductor"
export TRITON_CACHE_DIR="$QUALITY_ROOT/cache/triton"
export TORCH_EXTENSIONS_DIR=/data/code/FastWAM/audit_runs/world_action_temporal_20261110_v1/cache/torch_extensions
export CUDA_CACHE_PATH="$QUALITY_ROOT/cache/cuda"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
QUALITY_AUDITS=/data/code/FastWAM/audit_runs
QUALITY_BASE="$QUALITY_AUDITS/action_residual_acs_20261019_v1"
QUALITY_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$QUALITY_ROOT:$QUALITY_AUDITS/action_quality_gate_20261115_v1:$QUALITY_AUDITS/rescue_signal_video_action_20261114_v1:$QUALITY_AUDITS/world_action_signal_discovery_20261111_v1:$QUALITY_AUDITS/world_action_temporal_20261110_v1:$QUALITY_AUDITS/world_action_value_probe_20261108_v2:$QUALITY_BASE:$QUALITY_AUDITS/dynamic_budget_value_20261103_v1:$QUALITY_AUDITS/global_dynamic_cache_20261025_v1:$QUALITY_AUDITS/world_read_diagnostic_20261020_v1:$QUALITY_AUDITS/video_refresh_20261021_v1:$QUALITY_BASE/source/src:$QUALITY_DEPS/runtime_numpy126_v1:$QUALITY_DEPS/runtime_extra_deps_v1:$QUALITY_DEPS/runtime_deps_v1/rmbench_eval_deps:$QUALITY_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$QUALITY_BASE/source"
python -c 'import subprocess; x=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(x)==1 and int(x[0])<600,x'
python -c 'import torch; assert torch.cuda.is_available(); print("CUDA_READY", torch.cuda.get_device_name(0))'
timeout --signal=TERM --kill-after=30s 1800 python -u "$QUALITY_ROOT/collect_supplement.py"
