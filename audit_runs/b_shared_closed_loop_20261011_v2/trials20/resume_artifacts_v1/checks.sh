#!/usr/bin/env bash
set -euo pipefail
AB_TRIALS=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20
AB_RESUME="$AB_TRIALS/resume_artifacts_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_RESUME/checks.log" 2>&1
cd "$AB_RESUME"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_traces
bash "$AB_TRIALS/libero20_v1/checks.sh"
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
p=Path.cwd();manifest=json.loads((p/'MANIFEST.json').read_text())
for name,h in manifest['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
(p/'CHECKS_PASSED.json').write_text(json.dumps({'passed':True,'synthetic_trace_tests':7,
    'libero_configuration_tests':5,'libero_input_audit':'../libero20_v1/INPUT_AUDIT.json',
    'manifest_sha256':hashlib.sha256((p/'MANIFEST.json').read_bytes()).hexdigest(),
    'no_rollout_or_sr':True},indent=2)+'\n')
PY
