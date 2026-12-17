#!/usr/bin/env bash
set -euo pipefail
FRONTIER_ROOT=/data/code/FastWAM/audit_runs/corrected_budget_frontier_20261108_v1
FRONTIER_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
FRONTIER_PROBE=/data/code/FastWAM/audit_runs/world_action_value_probe_20261108_v2
FRONTIER_ATTEMPT="${1:?attempt required}"
[[ "$FRONTIER_ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
FRONTIER_LOG="$FRONTIER_ROOT/jobs/$FRONTIER_ATTEMPT"
mkdir -p "$FRONTIER_LOG"
exec > >(tee -a "$FRONTIER_LOG/worker.log") 2>&1
trap 'FRONTIER_EXIT=$?; printf "%s\n" "$FRONTIER_EXIT" > "$FRONTIER_LOG/exit_code.txt"' EXIT
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export HF_HOME="$(mktemp -d /tmp/corrected-frontier-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/corrected-frontier-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$FRONTIER_ROOT/cache/$FRONTIER_ATTEMPT/inductor"
export TRITON_CACHE_DIR="$FRONTIER_ROOT/cache/$FRONTIER_ATTEMPT/triton"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
FRONTIER_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$FRONTIER_ROOT:$FRONTIER_PROBE:$FRONTIER_BASE:/data/code/FastWAM/audit_runs/dynamic_budget_value_20261103_v1:/data/code/FastWAM/audit_runs/global_dynamic_cache_20261025_v1:/data/code/FastWAM/audit_runs/world_read_diagnostic_20261020_v1:$FRONTIER_BASE/source/src:$FRONTIER_DEPS/runtime_numpy126_v1:$FRONTIER_DEPS/runtime_extra_deps_v1:$FRONTIER_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$FRONTIER_BASE/source"
python "$FRONTIER_ROOT/freeze.py" --check
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(),torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert "H100" in torch.cuda.get_device_name(0); assert torch.backends.cudnn.version()==90701'
timeout --signal=TERM --kill-after=60s 7200s python -u "$FRONTIER_ROOT/run_experiment.py" --attempt "$FRONTIER_ATTEMPT"
