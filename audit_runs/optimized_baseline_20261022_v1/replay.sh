#!/usr/bin/env bash
# Run the already validated profile implementation into a NEW output directory.
# Usage on one H100 worker: bash replay.sh /absolute/new/attempt-directory
set -euo pipefail
BASELINE_ROOT=/data/code/FastWAM/audit_runs/optimized_baseline_20261022_v1
BASELINE_OUTPUT="${1:?absolute new output directory required}"
[[ "$BASELINE_OUTPUT" = /* ]] || { echo 'Output must be absolute' >&2; exit 2; }
[[ ! -e "$BASELINE_OUTPUT" ]] || { echo 'Output already exists' >&2; exit 2; }
BASELINE_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
BASELINE_ACTION=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
BASELINE_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
BASELINE_PYTHON=/data/code/FastWAM/.venv/bin/python
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BASELINE_CUDNN=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="$BASELINE_CUDNN:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export PYTHONPATH="$BASELINE_VIDEO:$BASELINE_ACTION:$BASELINE_ACTION/source/src:$BASELINE_DEPS/runtime_numpy126_v1:$BASELINE_DEPS/runtime_extra_deps_v1:$BASELINE_DEPS/runtime_deps_v1/rmbench_eval_deps"
export HF_HOME="$(mktemp -d /tmp/optimized-baseline-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/optimized-baseline-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/optimized-baseline-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/optimized-baseline-triton.XXXXXX)"
"$BASELINE_PYTHON" "$BASELINE_ROOT/verify.py" --assets
"$BASELINE_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); assert torch.backends.cudnn.version()==90701'
cd "$BASELINE_ACTION/source"
exec timeout --signal=TERM --kill-after=60s 10800 "$BASELINE_PYTHON" -u \
  "$BASELINE_VIDEO/profile_video.py" --attempt "$BASELINE_OUTPUT" --method video_cg_textcache
