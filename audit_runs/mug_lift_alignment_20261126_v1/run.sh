#!/usr/bin/env bash
set -eu
root=/data/code/FastWAM/audit_runs/mug_lift_alignment_20261126_v1
parent=/data/code/FastWAM/audit_runs/phase_budget_closed_loop_20261125_v1
export SR_TASK=hanging_mug SR_METHOD=search PYTHONDONTWRITEBYTECODE=1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
source /data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONPATH="$(sed -n 's/^export PYTHONPATH="\(.*\)"$/\1/p' "$parent/runtime_env_sco.sh" | sed 's|$STAGE_ROOT|/data/code/FastWAM/audit_runs/phase_budget_closed_loop_20261125_v1|g;s|$STAGE_AUDITS|/data/code/FastWAM/audit_runs|g;s|$STAGE_BASE|/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1|g;s|$STAGE_DEPS|/data/code/FastWAM/data/robotwin_h64_assets|g')"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 DIFFSYNTH_SKIP_DOWNLOAD=true
export TORCH_EXTENSIONS_DIR="$parent/cache/hanging_mug/torch_extensions"
export XDG_CACHE_HOME="$root/runtime/cache" MPLCONFIGDIR="$root/runtime/mpl" HF_HOME="$parent/cache/hanging_mug/hf"
mkdir -p "$root/runtime"
exec /data/code/FastWAM/.venv/bin/python -B "$root/replay.py" > "$root/runtime/replay${MUG_REPLAY_SHARD:+_$MUG_REPLAY_SHARD}.log" 2>&1
