#!/usr/bin/env bash
set -euo pipefail
run="$(cd "$(dirname "$0")" && pwd)"
split="${1:?calibration or validation}"
[[ "$split" == calibration || "$split" == validation ]]
shift
suffix="$split"
if [[ "${1:-}" == --legacy-tasks-only ]]; then suffix="${split}_old16"; fi
mkdir -p "$run/jobs"
exec 9>"$run/jobs/decode_$split.lock"
flock -n 9 || { echo "already running $split" >&2; exit 75; }
exec >>"$run/jobs/decode_$suffix.log" 2>&1
receipt="$run/jobs/decode_$suffix.status"
set_status() { echo "$1" > "$receipt.tmp"; mv -f "$receipt.tmp" "$receipt"; }
set_status "RUNNING since=$(date -Iseconds)"
trap 'status=$?; if (( status != 0 )); then set_status "FAILED exit=$status"; fi' EXIT
export CUDA_VISIBLE_DEVICES=""
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1
audit="$(dirname "$run")"
repo="$(dirname "$audit")"
deps="$repo/data/robotwin_h64_assets"
export PYTHONPATH="$run:$audit/action_residual_acs_20261019_v1/source/src:$deps/runtime_numpy126_v1:$deps/runtime_extra_deps_v1:$deps/runtime_deps_v1/rmbench_eval_deps:$deps/runtime_deps_v1/curobo-v0.7.8/src"
export HF_HOME="$run/cache/hf" XDG_CACHE_HOME="$run/cache/xdg" MPLCONFIGDIR="$run/cache/matplotlib"
"$repo/.venv/bin/python" -B "$run/decode_data.py" "$split" "$@"
"$repo/.venv/bin/python" -B "$run/verify_inputs.py" "$split" "$@"
set_status DONE
