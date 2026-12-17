#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
PAIR_LIST="${2:?frozen pair-list path required}"
shift 2
BASE=/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1
CAUSAL="$BASE/source_causal_v1"
PROFILE="$BASE/profile_analysis_v1"
test ! -e "$OUTPUT"
test -s "$PAIR_LIST"
test -s "$PROFILE/PROFILE_COMPLETE.json"
test -s "$BASE/causal_analysis_v1/FULL_CAUSAL_ANALYSIS_COMPLETE.json"
export FASTWAM_AUDIT_SOURCE="$CAUSAL"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export PYTHONPATH="$BASE/deps_numpy126:$SOURCE:$CAUSAL/src:$CAUSAL/audit${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$(mktemp -d /tmp/fastwam-pairwise-hf.XXXXXX)"
export OMP_NUM_THREADS=8
LOG="${OUTPUT}.worker.log"
test ! -e "$LOG"
exec > >(tee "$LOG") 2>&1
trap 'status=$?; printf "worker_exit_status=%s at %s\n" "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"' EXIT
python - "$SOURCE" "$CAUSAL" "$PAIR_LIST" <<'PY'
import hashlib,json,sys
from pathlib import Path
for root in map(Path,sys.argv[1:3]):
    manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text())
    for rel,digest in manifest['files'].items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest,rel
    print('source verified',root,len(manifest['files']),flush=True)
pair_list=Path(sys.argv[3]);payload=json.loads(pair_list.read_text())
assert payload['status']=='frozen_before_pairwise_inference'
assert 40<=sum(x['kind']=='candidate' for x in payload['pairs'])<=80
print('pair list verified',len(payload['pairs']),flush=True)
PY
test "$(sha256sum "$PROFILE/PROFILE_COMPLETE.json" | cut -d' ' -f1)" = 00b6676c1c347b2d2a6f5e32800ff1c6b710249b53bf78b4c111e786a9e616a7
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
python -c 'import torch,numpy; print("cuda",torch.cuda.is_available(),torch.cuda.get_device_name(0),"numpy",numpy.__version__,flush=True)'
python -u "$SOURCE/test_edge_hooks.py"
python -u "$SOURCE/run_pairwise.py" --pairs "$PAIR_LIST" --output "$OUTPUT" "$@"
