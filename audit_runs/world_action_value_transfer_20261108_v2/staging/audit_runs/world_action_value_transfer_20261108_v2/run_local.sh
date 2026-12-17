#!/usr/bin/env bash
# Local entry point for the v2 probe, after staging is installed at /data/code/FastWAM.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
if [[ "$ROOT" != /data/code/FastWAM ]]; then
  echo "Expected repository at /data/code/FastWAM; got $ROOT" >&2
  exit 2
fi
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="${HF_HOME:-/tmp/world-action-value-hf-local}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/world-action-value-mpl-local}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/world-action-value-inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/world-action-value-triton}"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export PATH="$ROOT/.venv/bin:$PATH"
VALUE_PROBE_DEPS="$ROOT/data/robotwin_h64_assets"
export PYTHONPATH="$ROOT/audit_runs/world_action_value_probe_20261108_v2:$ROOT/audit_runs/global_dynamic_cache_20261025_v1:$ROOT/audit_runs/action_residual_acs_20261019_v1:$ROOT/audit_runs/dynamic_budget_value_20261103_v1:$ROOT/audit_runs/world_read_diagnostic_20261020_v1:$ROOT/audit_runs/action_residual_acs_20261019_v1/source/src:$VALUE_PROBE_DEPS/runtime_numpy126_v1:$VALUE_PROBE_DEPS/runtime_extra_deps_v1:$VALUE_PROBE_DEPS/runtime_deps_v1/rmbench_eval_deps"
python "$HERE/check_env.py"
exec bash "$ROOT/audit_runs/world_action_value_probe_20261108_v2/worker.sh" "${1:-local1}"
