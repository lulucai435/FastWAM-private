#!/usr/bin/env bash
set -euo pipefail
AUDIT_ROOT=/data/code/FastWAM/audit_runs/fastwam_joint_budget_20261024_v1
AUDIT_BASE=/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1
AUDIT_VIDEO=/data/code/FastWAM/audit_runs/video_refresh_20261021_v1
AUDIT_KIND="${1:?full/global25/global50 required}"
case "$AUDIT_KIND" in full|global25|global50) ;; *) exit 2 ;; esac
AUDIT_ID="$(cat /proc/sys/kernel/random/uuid)"
mkdir -p "$AUDIT_ROOT/jobs/$AUDIT_KIND/logs"
exec > >(tee "$AUDIT_ROOT/jobs/$AUDIT_KIND/logs/$AUDIT_ID.log") 2>&1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
AUDIT_CUDNN_LIB=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
test -f "$AUDIT_CUDNN_LIB/libcudnn.so.9"
test -f "$AUDIT_CUDNN_LIB/libcudnn_graph.so.9"
export LD_LIBRARY_PATH="$AUDIT_CUDNN_LIB:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME="$(mktemp -d /tmp/joint-budget-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/joint-budget-mpl.XXXXXX)"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
AUDIT_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$AUDIT_ROOT:$AUDIT_VIDEO:$AUDIT_BASE:$AUDIT_BASE/source/src:$AUDIT_DEPS/runtime_numpy126_v1:$AUDIT_DEPS/runtime_extra_deps_v1:$AUDIT_DEPS/runtime_deps_v1/rmbench_eval_deps"
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/joint-budget-inductor.XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/joint-budget-triton.XXXXXX)"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$AUDIT_BASE/source"
python "$AUDIT_ROOT/job_support.py" "$AUDIT_KIND"
python -c 'from experiment import verify; verify()'
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1; assert torch.backends.cudnn.version()==90701'
python -u "$AUDIT_ROOT/test_joint.py"
python -u "$AUDIT_ROOT/run_experiment.py" --kind "$AUDIT_KIND" --attempt "$AUDIT_ROOT/jobs/$AUDIT_KIND/attempts/$AUDIT_ID"
python -u "$AUDIT_ROOT/analyze.py" --if-ready
