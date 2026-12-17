#!/usr/bin/env bash
set -euo pipefail
STAGE_ROOT="$(cd "$(dirname "$0")" && pwd)"
STAGE_SHARD="${SR_SHARD:-${SR_ARM:?arm required}_${ROLLOUT_ATTEMPT:?attempt required}}"
STAGE_AUDITS=/data/code/FastWAM/audit_runs
STAGE_BASE="$STAGE_AUDITS/action_residual_acs_20261019_v1"
STAGE_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
else
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
[[ -f "$VK_ICD_FILENAMES" ]]
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
unset __EGL_VENDOR_LIBRARY_FILENAMES
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
STAGE_CUDNN=$(/data/code/FastWAM/.venv/bin/python -c 'from pathlib import Path; p=sorted(Path("/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert len(p)==8; print(":".join(map(str,p)))')
export LD_PRELOAD="$STAGE_CUDNN:/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=2 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTHONPATH="$STAGE_ROOT:$STAGE_ROOT/..:$STAGE_AUDITS/acs50_10scenes_20261126_v1:$STAGE_AUDITS/world_action_temporal_20261110_v1:$STAGE_AUDITS/world_action_value_probe_20261108_v2:$STAGE_BASE:$STAGE_AUDITS/dynamic_budget_value_20261103_v1:$STAGE_AUDITS/global_dynamic_cache_20261025_v1:$STAGE_AUDITS/world_read_diagnostic_20261020_v1:$STAGE_AUDITS/video_refresh_20261021_v1:$STAGE_BASE/source/src:$STAGE_DEPS/runtime_numpy126_v1:$STAGE_DEPS/runtime_extra_deps_v1:$STAGE_DEPS/runtime_deps_v1/rmbench_eval_deps:$STAGE_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export XDG_CACHE_HOME="$STAGE_ROOT/cache/$STAGE_SHARD/xdg" HF_HOME="$STAGE_ROOT/cache/$STAGE_SHARD/hf" MPLCONFIGDIR="$STAGE_ROOT/cache/$STAGE_SHARD/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$STAGE_ROOT/cache/$STAGE_SHARD/inductor" TRITON_CACHE_DIR="$STAGE_ROOT/cache/$STAGE_SHARD/triton"
export TORCH_EXTENSIONS_DIR="$STAGE_ROOT/cache/$STAGE_SHARD/torch_extensions"
export CUDA_CACHE_PATH="$STAGE_ROOT/cache/$STAGE_SHARD/cuda"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$STAGE_ROOT/bin/$STAGE_SHARD" "$TORCH_EXTENSIONS_DIR"
ln -sfn /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$STAGE_ROOT/bin/$STAGE_SHARD/ffmpeg"
export PATH="$STAGE_ROOT/bin/$STAGE_SHARD:/data/code/FastWAM/.venv/bin:$PATH"
exec /data/code/FastWAM/.venv/bin/python -B "$@"
