#!/usr/bin/env bash
set -euo pipefail
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_OUTPUT="${1:?complete profile output required}"
CAUSAL_OUTPUT="${2:?causal output required}"
shift 2
export FASTWAM_AUDIT_SOURCE="$SOURCE"
export DIFFSYNTH_MODEL_BASE_PATH="/share/L202500128/ckpt/MemoryWAM/models"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/deps_numpy126:$SOURCE/src:$SOURCE/audit${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export HF_HOME="$(mktemp -d /tmp/robotwin-head-causal-hf.XXXXXX)"
export OMP_NUM_THREADS=8
python - "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
source=Path(sys.argv[1]); manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
print('source verified',len(manifest['files']),flush=True)
PY
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
python -c 'import numpy,torch; print("numpy",numpy.__version__,"cuda",torch.cuda.is_available(),torch.cuda.get_device_name(0),flush=True)'
timeout --signal=TERM --kill-after=30s 6h python -u "$SOURCE/audit/run_causal.py" \
  --profile-output "$PROFILE_OUTPUT" --output "$CAUSAL_OUTPUT" "$@"
