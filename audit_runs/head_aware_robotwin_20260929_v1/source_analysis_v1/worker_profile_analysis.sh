#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export PYTHONPATH="$SOURCE/audit${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MPLCONFIGDIR="$(mktemp -d /tmp/robotwin-head-mpl.XXXXXX)"
python - "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
source=Path(sys.argv[1]); manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
print('analysis source verified',len(manifest['files']),flush=True)
PY
PLAN="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/FULL_PROFILE_PLAN.json"
test "$(sha256sum "$PLAN" | cut -d' ' -f1)" = d29490c75775e1efe1cbc47a52a7be211b0d1b44a80292357a3803890ce3b889
python -c 'import numpy,pandas,matplotlib; print("numpy",numpy.__version__,"pandas",pandas.__version__,"matplotlib",matplotlib.__version__,flush=True)'
python -u "$SOURCE/audit/merge_profile_and_analyze.py" --output "$OUTPUT"
