#!/usr/bin/env bash
set -euo pipefail
WAM_ROOT=/data/code/FastWAM/audit_runs/next_wam_20261022_v1
WAM_KIND="${1:?sr or motus}"
WAM_ATTEMPT="$WAM_ROOT/jobs/$WAM_KIND/attempts/$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$WAM_ATTEMPT"
exec > >(tee "$WAM_ATTEMPT/worker.log") 2>&1
trap 'WAM_EXIT=$?; printf "%s\n" "$WAM_EXIT" > "$WAM_ATTEMPT/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
WAM_CUDNN=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="$WAM_CUDNN:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME="$(mktemp -d /tmp/next-wam-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/next-wam-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/next-wam-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/next-wam-triton.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
WAM_PYTHON=/data/code/FastWAM/.venv/bin/python
WAM_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
WAM_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
WAM_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
"$WAM_PYTHON" "$WAM_ROOT/job_support.py" "$WAM_KIND"
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
"$WAM_PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.backends.cudnn.version()==90701'
if [[ "$WAM_KIND" == sr ]]; then
  export PYTHONPATH="$WAM_ROOT:$WAM_VIDEO:$WAM_BASE:$WAM_ROOT/fastwam_source/src:$WAM_DEPS/runtime_numpy126_v1:$WAM_DEPS/runtime_extra_deps_v1:$WAM_DEPS/runtime_deps_v1/rmbench_eval_deps:$WAM_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
  export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
  if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
  else
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  fi
  mkdir -p "$WAM_ATTEMPT/bin"
  ln -s /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$WAM_ATTEMPT/bin/ffmpeg"
  export PATH="$WAM_ATTEMPT/bin:/data/code/FastWAM/.venv/bin:$PATH"
  "$WAM_PYTHON" -u "$WAM_ROOT/run_sr.py" "$WAM_ATTEMPT"
elif [[ "$WAM_KIND" == motus ]]; then
  export PYTHONPATH="$WAM_ROOT/motus_deps:$WAM_ROOT/motus_source/inference/robotwin/Motus:$WAM_ROOT/motus_source/inference/robotwin/Motus/bak:$WAM_ROOT:$WAM_DEPS/runtime_numpy126_v1:$WAM_DEPS/runtime_extra_deps_v1:$WAM_DEPS/runtime_deps_v1/rmbench_eval_deps"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  "$WAM_PYTHON" -u "$WAM_ROOT/run_motus.py" "$WAM_ATTEMPT"
else
  echo 'Unknown job kind' >&2
  exit 2
fi
