#!/usr/bin/env bash
set -euo pipefail
VALUE_VALIDATION_ROOT=/data/code/FastWAM/audit_runs/world_action_value_validation_20261108_v1
VALUE_VALIDATION_PROBE=/data/code/FastWAM/audit_runs/world_action_value_probe_20261108_v2
VALUE_VALIDATION_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
VALUE_VALIDATION_SEGMENTS=/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1
VALUE_VALIDATION_FEATURES=/data/code/FastWAM/audit_runs/dynamic_budget_value_20261103_v1
VALUE_VALIDATION_REFERENCE=/data/code/FastWAM/audit_runs/world_read_diagnostic_20261020_v1
VALUE_VALIDATION_ATTEMPT="${1:?attempt required}"
[[ "$VALUE_VALIDATION_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
VALUE_VALIDATION_LOG="$VALUE_VALIDATION_ROOT/jobs/$VALUE_VALIDATION_ATTEMPT"
mkdir -p "$VALUE_VALIDATION_LOG"
exec > >(tee -a "$VALUE_VALIDATION_LOG/worker.log") 2>&1
trap 'VALUE_VALIDATION_EXIT=$?; printf "%s\n" "$VALUE_VALIDATION_EXIT" > "$VALUE_VALIDATION_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/world-action-value-validation-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/world-action-value-validation-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$VALUE_VALIDATION_ROOT/cache/$VALUE_VALIDATION_ATTEMPT/inductor"
export TRITON_CACHE_DIR="$VALUE_VALIDATION_ROOT/cache/$VALUE_VALIDATION_ATTEMPT/triton"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
VALUE_VALIDATION_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$VALUE_VALIDATION_ROOT:$VALUE_VALIDATION_PROBE:$VALUE_VALIDATION_BASE:$VALUE_VALIDATION_FEATURES:$VALUE_VALIDATION_SEGMENTS:$VALUE_VALIDATION_REFERENCE:$VALUE_VALIDATION_BASE/source/src:$VALUE_VALIDATION_DEPS/runtime_numpy126_v1:$VALUE_VALIDATION_DEPS/runtime_extra_deps_v1:$VALUE_VALIDATION_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$VALUE_VALIDATION_BASE/source"
python "$VALUE_VALIDATION_ROOT/seal.py" --check
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert "H100" in torch.cuda.get_device_name(0); assert torch.backends.cudnn.version()==90701'
python -u "$VALUE_VALIDATION_ROOT/collect.py" --attempt "$VALUE_VALIDATION_ATTEMPT"
python -u "$VALUE_VALIDATION_ROOT/analysis.py" --dataset-dir "$VALUE_VALIDATION_ROOT/attempts/$VALUE_VALIDATION_ATTEMPT/dataset" --output "$VALUE_VALIDATION_ROOT/attempts/$VALUE_VALIDATION_ATTEMPT/analysis"
