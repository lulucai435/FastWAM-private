#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANALYSIS_OUTPUT="${1:?analysis output required}"
SELECTION_OUTPUT="${2:?selection output required}"
PLOT_OUTPUT="${3:?plot output required}"
shift 3
CAPTURE_DIRS=("$@")
test "${#CAPTURE_DIRS[@]}" -ge 1
test ! -e "$ANALYSIS_OUTPUT"
test ! -e "$SELECTION_OUTPUT"
test ! -e "$PLOT_OUTPUT"
test ! -e "${ANALYSIS_OUTPUT}.worker.log"
exec > >(tee "${ANALYSIS_OUTPUT}.worker.log") 2>&1
trap 'status=$?; printf "worker_exit_status=%s at %s\n" "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"' EXIT
for directory in "${CAPTURE_DIRS[@]}"; do
  test -s "$directory/DIVERSITY_CAPTURE_COMPLETE.json"
done
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export PYTHONPATH="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/deps_numpy126${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
python - "$SOURCE" <<'PY'
import hashlib,json,sys
from pathlib import Path
source=Path(sys.argv[1]); manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
print('analysis source verified',len(manifest['files']),flush=True)
PY
mapfile -t STATE_IDS < <(python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
root=Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
cohort=json.loads((root/'cohort_manifest.json').read_text())
by_task=defaultdict(list)
for state in cohort['states']:
    by_task[int(state['task_index'])].append(state)
assert len(by_task)==12
selected=[]
for states in by_task.values():
    first=min(int(state['episode_index']) for state in states)
    selected.extend(int(state['state_id']) for state in states if int(state['episode_index'])==first)
assert len(selected)==36
print(*sorted(selected),sep='\n')
PY
)
test "${#STATE_IDS[@]}" -eq 36
python -u "$SOURCE/analyze_diversity.py" --capture-dirs "${CAPTURE_DIRS[@]}" \
  --state-ids "${STATE_IDS[@]}" --output "$ANALYSIS_OUTPUT"
python -u "$SOURCE/select_pairs.py" --analysis "$ANALYSIS_OUTPUT" \
  --output "$SELECTION_OUTPUT"
cp "$SELECTION_OUTPUT/candidate_pairs.csv" "$ANALYSIS_OUTPUT/candidate_pairs.csv"
python -u "$SOURCE/generate_control_pool.py" --candidates "$SELECTION_OUTPUT/candidate_pairs.json" \
  --output "$SELECTION_OUTPUT/control_pool.json"
python -u "$SOURCE/plot_diversity.py" --analysis "$ANALYSIS_OUTPUT" --plots "$PLOT_OUTPUT"
test -s "$ANALYSIS_OUTPUT/DIVERSITY_ANALYSIS_COMPLETE.json"
test -s "$SELECTION_OUTPUT/candidate_pairs.json"
test -s "$SELECTION_OUTPUT/control_pool.json"
test -s "$ANALYSIS_OUTPUT/PHASE_A_DESCRIPTIVE_SUMMARY.json"
