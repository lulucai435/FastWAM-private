#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
shift
PROFILE="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/profile_analysis_v1"
export FASTWAM_AUDIT_SOURCE="$SOURCE"
export DIFFSYNTH_MODEL_BASE_PATH="/share/L202500128/ckpt/MemoryWAM/models"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/deps_numpy126:$SOURCE/src:$SOURCE/audit${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$(mktemp -d /tmp/robotwin-head-causal-hf.XXXXXX)"
export OMP_NUM_THREADS=8
python - "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
source=Path(sys.argv[1]); manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
print('causal source verified',len(manifest['files']),flush=True)
PY
test "$(sha256sum "$PROFILE/PROFILE_COMPLETE.json" | cut -d' ' -f1)" = 00b6676c1c347b2d2a6f5e32800ff1c6b710249b53bf78b4c111e786a9e616a7
test "$(sha256sum "$PROFILE/run_metadata.json" | cut -d' ' -f1)" = 96e3b312bf93d92e0b3f00b3aba055462f2188842b7744299bb0dbb516297fcf
test "$(sha256sum "$PROFILE/candidate_video_heads.json" | cut -d' ' -f1)" = 2325a10bdadd514c54b6a28de5ad26139f0c87ee18b9961b6b49be420fd22c1d
test "$(sha256sum "$PROFILE/candidate_action_heads.json" | cut -d' ' -f1)" = be2fc7c56608634ad40cb98a3b9560121fc1ea5d2c8a1959197ffdcc483e3043
test "$(sha256sum "$PROFILE/candidate_mixed_heads.json" | cut -d' ' -f1)" = 428ec437a031208b57ea5215cbd85c25f3dee2e45dbfbdf26026bf82a99f917f
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
python -c 'import numpy,torch; print("numpy",numpy.__version__,"cuda",torch.cuda.is_available(),torch.cuda.get_device_name(0),flush=True)'
python -u "$SOURCE/audit/run_causal.py" --profile-output "$PROFILE" --output "$OUTPUT" "$@"
