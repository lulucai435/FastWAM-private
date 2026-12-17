#!/usr/bin/env bash
set -euo pipefail
AB_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
AB_LAUNCH="$AB_ROOT/trials20/libero20_v1"
AB_SOURCE="$AB_ROOT/recovery_v1/libero_source"
AB_STAGE="$1"
AB_METHOD="$2"
AB_ATTEMPT="$3"
AB_ATTEMPT_DIR="$AB_LAUNCH/attempts/$AB_ATTEMPT"
if [[ "${AB_BOUNDED:-0}" != 1 ]]; then
  mkdir -p "$AB_ATTEMPT_DIR"
  export AB_BOUNDED=1
  exec timeout --signal=TERM --kill-after=60s 28800 bash "$0" "$@" > "$AB_ATTEMPT_DIR/worker.log" 2>&1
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
export PYTHONPATH="$AB_LAUNCH:$AB_ROOT/recovery_v1:$AB_ROOT/common:$AB_SOURCE:$AB_SOURCE/src:$AB_SOURCE/experiments/ab_video_kv:$AB_SOURCE/experiments/libero:$AB_SOURCE/audit:/data/code/FastWAM/third_party/LIBERO"
export LIBERO_CONFIG_PATH="$AB_SOURCE/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets/models
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
cd "$AB_SOURCE"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__,torch.cuda.get_device_name(0),flush=True)'
python -u "$AB_LAUNCH/run_stage.py" "$AB_STAGE" "$AB_METHOD" "$AB_ATTEMPT"
