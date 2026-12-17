#!/usr/bin/env bash
set -euo pipefail
ROLLOUT_ROOT=/data/code/FastWAM/audit_runs/cache_repair_rollout_20261030_v2
ROLLOUT_SHARD="${1:?shard required}"
case "$ROLLOUT_SHARD" in 0|1|2|3) ;; *) exit 2 ;; esac
export ROLLOUT_ATTEMPT="$(cat /proc/sys/kernel/random/uuid)"
ROLLOUT_LOG="$ROLLOUT_ROOT/jobs/$ROLLOUT_SHARD/attempts/$ROLLOUT_ATTEMPT"
mkdir -p "$ROLLOUT_LOG"
exec > >(tee "$ROLLOUT_LOG/worker.log") 2>&1
trap 'ROLLOUT_EXIT=$?; printf "%s\n" "$ROLLOUT_EXIT" > "$ROLLOUT_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ROLLOUT_CUDNN=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="$ROLLOUT_CUDNN:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/global-rollout-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/global-rollout-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/global-rollout-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/global-rollout-triton.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
ROLLOUT_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
ROLLOUT_DYNAMIC=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
ROLLOUT_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
ROLLOUT_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$ROLLOUT_ROOT:$ROLLOUT_DYNAMIC:$ROLLOUT_VIDEO:$ROLLOUT_BASE:$ROLLOUT_BASE/source/src:$ROLLOUT_DEPS/runtime_numpy126_v1:$ROLLOUT_DEPS/runtime_extra_deps_v1:$ROLLOUT_DEPS/runtime_deps_v1/rmbench_eval_deps:$ROLLOUT_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
else
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
mkdir -p "$ROLLOUT_LOG/bin"
ln -s /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$ROLLOUT_LOG/bin/ffmpeg"
export PATH="$ROLLOUT_LOG/bin:/data/code/FastWAM/.venv/bin:$PATH"
cd "$ROLLOUT_ROOT"
python -c 'from run_common import verify; verify(); print("MANIFEST_VERIFIED")'
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'
if [[ "$ROLLOUT_SHARD" == 0 ]]; then
  python -u "$ROLLOUT_ROOT/gpu_preflight.py"
else
  python -u "$ROLLOUT_ROOT/gpu_preflight.py" --check
fi
if [[ "$ROLLOUT_SHARD" == 3 ]]; then
  bash "$ROLLOUT_ROOT/global60_worker.sh"
fi
python -u "$ROLLOUT_ROOT/run_shard.py" "$ROLLOUT_SHARD"
