#!/usr/bin/env bash
set -euo pipefail
DYNAMIC_ROOT=/data/code/FastWAM/audit_runs/rescue_signal_20261112_v1
export ROLLOUT_ATTEMPT="${1:?attempt required}"
[[ "$ROLLOUT_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
DYNAMIC_LOG="$DYNAMIC_ROOT/jobs/$ROLLOUT_ATTEMPT"
mkdir -p "$DYNAMIC_LOG"
exec > >(tee -a "$DYNAMIC_LOG/worker.log") 2>&1
trap 'DYNAMIC_EXIT=$?; printf "%s\n" "$DYNAMIC_EXIT" > "$DYNAMIC_LOG/exit_code.txt"' EXIT
exec 9>"$DYNAMIC_ROOT/jobs/worker.lock"
flock -n 9 || { echo 'Another worker owns this experiment'; exit 1; }
source /data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/temporal-value-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/temporal-value-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$DYNAMIC_ROOT/cache/inductor"
export TRITON_CACHE_DIR="$DYNAMIC_ROOT/cache/triton"
export TORCH_EXTENSIONS_DIR=/data/code/FastWAM/audit_runs/world_action_temporal_20261110_v1/cache/torch_extensions
export CUDA_CACHE_PATH="$DYNAMIC_ROOT/cache/cuda"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
DYNAMIC_AUDITS=/data/code/FastWAM/audit_runs
DYNAMIC_BASE="$DYNAMIC_AUDITS/action_residual_acs_20261019_v1"
DYNAMIC_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$DYNAMIC_ROOT:$DYNAMIC_AUDITS/world_action_signal_discovery_20261111_v1:$DYNAMIC_AUDITS/world_action_temporal_20261110_v1:$DYNAMIC_AUDITS/world_action_value_probe_20261108_v2:$DYNAMIC_BASE:$DYNAMIC_AUDITS/dynamic_budget_value_20261103_v1:$DYNAMIC_AUDITS/global_dynamic_cache_20261025_v1:$DYNAMIC_AUDITS/world_read_diagnostic_20261020_v1:$DYNAMIC_AUDITS/video_refresh_20261021_v1:$DYNAMIC_BASE/source/src:$DYNAMIC_DEPS/runtime_numpy126_v1:$DYNAMIC_DEPS/runtime_extra_deps_v1:$DYNAMIC_DEPS/runtime_deps_v1/rmbench_eval_deps:$DYNAMIC_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
mkdir -p "$DYNAMIC_LOG/bin"
ln -sfn /data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2 "$DYNAMIC_LOG/bin/ffmpeg"
export PATH="$DYNAMIC_LOG/bin:/data/code/FastWAM/.venv/bin:$PATH"
cd "$DYNAMIC_BASE/source"
exec 8>/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/jobs/worker.lock
flock -n 8 || { echo 'Rescue experiment owns GPU; refusing concurrent collection'; exit 1; }
python -c 'import subprocess; x=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(x)==1 and int(x[0])<600, x'
set +e
timeout --signal=TERM --kill-after=30s 1800 python -u "$DYNAMIC_ROOT/collect_features.py"
SIGNAL_EXIT=$?
set -e
exec 8>&-
python /data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/launch_local.py local_resume_after_signal_20261112_01 > "$DYNAMIC_LOG/rescue_resume.log" 2>&1
exit "$SIGNAL_EXIT"
