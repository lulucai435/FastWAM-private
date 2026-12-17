#!/usr/bin/env bash
set -euo pipefail
GLOBAL60_NEW=/data/code/FastWAM/audit_runs/cache_repair_rollout_20261030_v2
GLOBAL60_OLD=/data/code/FastWAM/audit_runs/global60_rollout_20261028_v1
export ROLLOUT_ATTEMPT="$(cat /proc/sys/kernel/random/uuid)"
GLOBAL60_LOG="$GLOBAL60_NEW/jobs/global60_baseline/attempts/$ROLLOUT_ATTEMPT"
mkdir -p "$GLOBAL60_LOG"
exec > >(tee "$GLOBAL60_LOG/worker.log") 2>&1
trap 'GLOBAL60_EXIT=$?; printf "%s\n" "$GLOBAL60_EXIT" > "$GLOBAL60_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
GLOBAL60_CUDNN=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="$GLOBAL60_CUDNN:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/repair-global60-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/repair-global60-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/repair-global60-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/repair-global60-triton.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
GLOBAL60_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
GLOBAL60_DYNAMIC=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
GLOBAL60_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
GLOBAL60_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$GLOBAL60_OLD:$GLOBAL60_DYNAMIC:$GLOBAL60_VIDEO:$GLOBAL60_BASE:$GLOBAL60_BASE/source/src:$GLOBAL60_DEPS/runtime_numpy126_v1:$GLOBAL60_DEPS/runtime_extra_deps_v1:$GLOBAL60_DEPS/runtime_deps_v1/rmbench_eval_deps:$GLOBAL60_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
else
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
mkdir -p "$GLOBAL60_LOG/bin"
ln -s /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$GLOBAL60_LOG/bin/ffmpeg"
export PATH="$GLOBAL60_LOG/bin:/data/code/FastWAM/.venv/bin:$PATH"
cd "$GLOBAL60_OLD"
python -u "$GLOBAL60_NEW/global60_resume.py" --preflight-only
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'
timeout --signal=TERM --kill-after=60s 43200 python -u "$GLOBAL60_NEW/global60_resume.py"
