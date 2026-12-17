#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
ROOT="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1"
PROFILE="$ROOT/profile_analysis_v1"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export PYTHONPATH="$SOURCE/audit${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MPLCONFIGDIR="$(mktemp -d /tmp/robotwin-causal-mpl.XXXXXX)"
python - "$SOURCE" "$ROOT" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,root=map(Path,sys.argv[1:])
manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
plan_path=root/'FULL_CAUSAL_PLAN.json'
assert hashlib.sha256(plan_path.read_bytes()).hexdigest()=='af609c1234e442f2646c939a2aa7688cd7c04463de963b0ba0d907715cf86091'
plan=json.loads(plan_path.read_text())
assert sorted(i for shard in plan['shards'] for i in shard['state_ids'])==list(range(108))
for shard in plan['shards']:
    result=json.loads((Path(shard['output'])/'CAUSAL_COMPLETE.json').read_text())
    assert result['state_ids']==shard['state_ids']
    assert result['candidate_heads']==15
    assert result['single_rows']==shard['expected_single_forward_rows']
    assert result['full_rows']==shard['expected_full_denoise_rows']
    assert result['sham_rows']==shard['expected_sham_calibration_rows']
    assert result['profile_run_metadata_sha256']==plan['profile_metadata_sha256']
print('causal analysis source and four shards verified',flush=True)
PY
python -c 'import numpy,pandas,matplotlib,scipy; print("numpy",numpy.__version__,"pandas",pandas.__version__,"scipy",scipy.__version__,flush=True)'
python -u "$SOURCE/audit/merge_shards.py" causal --output "$OUTPUT" \
  "$ROOT/gpu_causal_full_s00" "$ROOT/gpu_causal_full_s01" \
  "$ROOT/gpu_causal_full_s02" "$ROOT/gpu_causal_full_s03"
python -u "$SOURCE/audit/analyze_causal.py" --profile-output "$PROFILE" --causal-output "$OUTPUT"
python -u "$SOURCE/audit/analyze_episode_stability.py" "$PROFILE" --output "$OUTPUT"
python - "$OUTPUT" <<'PY'
import json,sys
from pathlib import Path
output=Path(sys.argv[1])
assert json.loads((output/'CAUSAL_COMPLETE.json').read_text())['state_ids']==list(range(108))
assert json.loads((output/'EPISODE_ANALYSIS_COMPLETE.json').read_text())['episodes']==36
assert (output/'causal_analysis.json').is_file()
(output/'FULL_CAUSAL_ANALYSIS_COMPLETE.json').write_text(json.dumps({
    'states':108,'episodes':36,'causal_analysis':'causal_analysis.json',
    'episode_stability':'head_stability_by_episode.csv',
},indent=2)+'\n')
print('FULL_CAUSAL_ANALYSIS_COMPLETE',flush=True)
PY
