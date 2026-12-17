#!/usr/bin/env bash
set -euo pipefail
VALUE_PROBE_ROOT=/data/code/FastWAM/audit_runs/world_action_value_probe_20261107_v1
VALUE_PROBE_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
VALUE_PROBE_SEGMENTS=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
VALUE_PROBE_FEATURES=/data/code/FastWAM/audit_runs/dynamic_budget_value_20261103_v1
VALUE_PROBE_REFERENCE=/data/code/FastWAM/audit_runs/world_read_diagnostic_20261020_v1
VALUE_PROBE_ATTEMPT="${1:?attempt required}"
[[ "$VALUE_PROBE_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
VALUE_PROBE_LOG="$VALUE_PROBE_ROOT/jobs/$VALUE_PROBE_ATTEMPT"
mkdir -p "$VALUE_PROBE_LOG"
exec > >(tee -a "$VALUE_PROBE_LOG/worker.log") 2>&1
trap 'VALUE_PROBE_EXIT=$?; printf "%s\n" "$VALUE_PROBE_EXIT" > "$VALUE_PROBE_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/world-action-value-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/world-action-value-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$VALUE_PROBE_ROOT/cache/$VALUE_PROBE_ATTEMPT/inductor"
export TRITON_CACHE_DIR="$VALUE_PROBE_ROOT/cache/$VALUE_PROBE_ATTEMPT/triton"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
VALUE_PROBE_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$VALUE_PROBE_ROOT:$VALUE_PROBE_SEGMENTS:$VALUE_PROBE_BASE:$VALUE_PROBE_FEATURES:$VALUE_PROBE_REFERENCE:$VALUE_PROBE_BASE/source/src:$VALUE_PROBE_DEPS/runtime_numpy126_v1:$VALUE_PROBE_DEPS/runtime_extra_deps_v1:$VALUE_PROBE_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$VALUE_PROBE_BASE/source"
python "$VALUE_PROBE_ROOT/seal.py" --check
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert "H100" in torch.cuda.get_device_name(0); assert torch.backends.cudnn.version()==90701'
python -u "$VALUE_PROBE_ROOT/run_experiment.py" --attempt "$VALUE_PROBE_ATTEMPT"
