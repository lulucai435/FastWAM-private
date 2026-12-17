#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/code/FastWAM/audit_runs/world_action_refresh_20261105_v1
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.venv/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TORCHINDUCTOR_CACHE_DIR="$ROOT/inductor_cache"
PY=/data/code/FastWAM/.venv/bin/python
ATTEMPT="${1:?Pass unique attempt name}"
[[ "$ATTEMPT" =~ ^[a-zA-Z0-9_-]+$ ]]
LOGDIR="$ROOT/jobs/$ATTEMPT"
mkdir -p "$LOGDIR"
exec > >(tee "$LOGDIR/worker.log") 2>&1
trap 'BENCH_EXIT=$?; printf "%s\n" "$BENCH_EXIT" > "$LOGDIR/exit_code.txt"' EXIT
"$PY" - "$ROOT" <<'PY'
import sys,hashlib,json
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/'MANIFEST.json').read_text())
for name,digest in manifest['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
print('MANIFEST_VERIFIED',len(manifest['files']),flush=True)
PY
"$PY" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
cd "$ROOT"
timeout --signal=TERM --kill-after=30s 3300s "$PY" benchmark.py --output "$ROOT/attempts/$ATTEMPT"
