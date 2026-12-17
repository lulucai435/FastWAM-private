#!/usr/bin/env bash
set -euo pipefail
AUDIT_ROOT=/data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1
mkdir -p "$AUDIT_ROOT/logs"
exec > >(tee -a "$AUDIT_ROOT/logs/$1.worker.log") 2>&1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# cuDNN components must come from the same PyTorch package. System driver
# directories remain before CUDA compatibility libraries for libcuda.so.
AUDIT_CUDNN_LIB=/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib
test -f "$AUDIT_CUDNN_LIB/libcudnn.so.9"
test -f "$AUDIT_CUDNN_LIB/libcudnn_graph.so.9"
export LD_LIBRARY_PATH="$AUDIT_CUDNN_LIB:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export HF_HOME="$(mktemp -d /tmp/block-audit-hf.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/block-audit-mpl.XXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$AUDIT_ROOT/compile_cache/$1"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
AUDIT_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="$AUDIT_ROOT:$AUDIT_ROOT/source/src:$AUDIT_DEPS/runtime_numpy126_v1:$AUDIT_DEPS/runtime_extra_deps_v1:$AUDIT_DEPS/runtime_deps_v1/rmbench_eval_deps"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
cd "$AUDIT_ROOT/source"
python - "$AUDIT_ROOT" <<'VERIFY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, digest in json.loads((root/'experiment_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
for name, digest in json.loads((root/'recovery_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
print('EXPERIMENT_AND_RECOVERY_MANIFESTS_VERIFIED', flush=True)
VERIFY
nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version --format=csv
python -c 'import torch; print("cuDNN", torch.backends.cudnn.version()); assert torch.backends.cudnn.version() == 90701; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
python -u "$AUDIT_ROOT/test_runtime.py"
python -u "$AUDIT_ROOT/run_recovery.py" --enable-block-skipping-audit --attempt "$1"
