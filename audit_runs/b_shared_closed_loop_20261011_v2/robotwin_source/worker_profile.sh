#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
shift
export FASTWAM_AUDIT_SOURCE="$SOURCE"
export DIFFSYNTH_MODEL_BASE_PATH="/share/L202500128/ckpt/MemoryWAM/models"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/deps_numpy126:$SOURCE/src:$SOURCE/audit${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$(mktemp -d /tmp/robotwin-head-hf.XXXXXX)"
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
FROZEN_ROOT="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/frozen_inputs_v1"
if [[ ! -s "$FROZEN_ROOT/FROZEN_INPUTS_COMPLETE.json" ]]; then
  echo 'Missing complete frozen input cohort' >&2
  exit 1
fi
test "$(sha256sum "$FROZEN_ROOT/FROZEN_INPUTS_COMPLETE.json" | cut -d' ' -f1)" = cdf8596cbc47258587b8ba3a5692aed754a7a9d8381fec3566ab80369b453781
python -u "$SOURCE/audit/run_profile.py" --output "$OUTPUT" "$@"
