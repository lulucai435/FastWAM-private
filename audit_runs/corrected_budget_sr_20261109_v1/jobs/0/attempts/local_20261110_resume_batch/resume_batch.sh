#!/usr/bin/env bash
set -euo pipefail
ROLLOUT_ROOT=/data/code/FastWAM/audit_runs/corrected_budget_sr_20261109_v1
export ROLLOUT_ATTEMPT="${1:?attempt name required}"
[[ "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
ROLLOUT_LOG="$ROLLOUT_ROOT/jobs/0/attempts/$ROLLOUT_ATTEMPT"
mkdir -p "$ROLLOUT_LOG"
exec > >(tee -a "$ROLLOUT_LOG/worker.log") 2>&1
trap 'ROLLOUT_EXIT=$?; printf "%s\n" "$ROLLOUT_EXIT" > "$ROLLOUT_LOG/exit_code.txt"' EXIT
source /data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/corrected-sr-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/corrected-sr-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$ROLLOUT_ROOT/cache/inductor"
export TRITON_CACHE_DIR="$ROLLOUT_ROOT/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
ROLLOUT_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
ROLLOUT_DYNAMIC=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
ROLLOUT_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
ROLLOUT_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$ROLLOUT_ROOT:$ROLLOUT_DYNAMIC:$ROLLOUT_VIDEO:$ROLLOUT_BASE:$ROLLOUT_BASE/source/src:$ROLLOUT_DEPS/runtime_numpy126_v1:$ROLLOUT_DEPS/runtime_extra_deps_v1:$ROLLOUT_DEPS/runtime_deps_v1/rmbench_eval_deps:$ROLLOUT_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
mkdir -p "$ROLLOUT_LOG/bin"
ln -sfn /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$ROLLOUT_LOG/bin/ffmpeg"
export PATH="$ROLLOUT_LOG/bin:/data/code/FastWAM/.venv/bin:$PATH"
cd "$ROLLOUT_ROOT"
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version,mig.mode.current --format=csv
python -c 'import torch; print("CUDA_READY",torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'

export TORCH_EXTENSIONS_DIR=/data/code/FastWAM/audit_runs/world_action_temporal_20261110_v1/cache/torch_extensions
export SR_METHOD=terminal_plain_b97_cg SR_TASK=hanging_mug
export SR_OUTPUT="$ROLLOUT_ROOT/runs/$SR_TASK/$SR_METHOD"
cd "$ROLLOUT_ROOT/robotwin_root"
timeout --signal=TERM --kill-after=60s 7200 python -u script/eval_policy.py --config "$SR_OUTPUT/config.json"
