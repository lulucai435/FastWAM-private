#!/usr/bin/env bash
set -euo pipefail
AB_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
AB_BENCH="$1"
AB_STAGE="$2"
AB_ATTEMPT="$3"
AB_METHOD="$4"
AB_SHARD="$5"
AB_SOURCE="$AB_ROOT/${AB_BENCH}_source"
test "$AB_BENCH" = robotwin
AB_ATTEMPT_DIR="$AB_ROOT/trials20/attempts/$AB_ATTEMPT"
if [[ "${AB_BOUNDED:-0}" != 1 ]]; then
  mkdir -p "$AB_ATTEMPT_DIR"
  export AB_BOUNDED=1
  exec timeout --signal=TERM --kill-after=60s 1500 bash "$0" "$@" > "$AB_ATTEMPT_DIR/worker.log" 2>&1
fi
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export AB_EXECUTION_MANIFEST="$AB_ROOT/EXECUTION_MANIFEST.json"
export FASTWAM_AUDIT_SOURCE="$AB_SOURCE"
export HF_HOME="$(mktemp -d /tmp/bshared-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/bshared-mpl.XXXXXX)"
export TORCH_EXTENSIONS_DIR="$AB_ROOT/cache/torch_extensions"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
AB_FFMPEG=/data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
mkdir -p "$AB_ATTEMPT_DIR/bin"
ln -s "$AB_FFMPEG" "$AB_ATTEMPT_DIR/bin/ffmpeg"
export PATH="$AB_ATTEMPT_DIR/bin:$PATH"
ffmpeg -version
export PYTHONPATH="$AB_ROOT/common:$AB_SOURCE:$AB_SOURCE/src:$AB_SOURCE/experiments/ab_video_kv:$AB_SOURCE/experiments/libero:$AB_SOURCE/audit:/data/code/FastWAM/third_party/LIBERO"
if [[ "$AB_BENCH" == libero ]]; then
  export LIBERO_CONFIG_PATH="$AB_SOURCE/configs/libero_runtime"
  export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
else
  AB_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
  export PYTHONPATH="$AB_DEPS/runtime_numpy126_v1:$AB_DEPS/runtime_extra_deps_v1:$AB_DEPS/runtime_deps_v1/rmbench_eval_deps:$AB_DEPS/runtime_deps_v1/curobo-v0.7.8/src:$PYTHONPATH"
  export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
  if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
  else
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  fi
  export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
fi
cd "$AB_SOURCE"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__,torch.cuda.get_device_name(0),flush=True)'
python -u "$AB_ROOT/trials20/scene_debug_v1/probe.py" --prior-calls 0 --label fresh
python -u "$AB_ROOT/trials20/scene_debug_v1/probe.py" --prior-calls 10 --label history10
python -u "$AB_ROOT/trials20/scene_debug_v1/probe.py" --prior-calls 0 --label fresh_repeat
