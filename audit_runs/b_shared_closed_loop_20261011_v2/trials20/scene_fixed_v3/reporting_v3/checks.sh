#!/usr/bin/env bash
set -euo pipefail
AB_REPORT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/scene_fixed_v3/reporting_v3
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_REPORT/checks.log" 2>&1
cd "$AB_REPORT"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_scene_report test_aggregate_scene
/data/code/FastWAM/.venv/bin/python run_report.py --audit-only
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
p=Path.cwd()
files=[p/name for name in ('run_report.py','test_scene_report.py','test_aggregate_scene.py','aggregate_scene.py','checks.sh')]
files.extend(p.parents[1]/'reporting'/name for name in ('aggregate.py','evidence.py','pair_evidence.py'))
(p/'CHECKS_PASSED.json').write_text(json.dumps({
    'passed':True,'synthetic_test_modules':['test_scene_report','test_aggregate_scene'],'real_record_audit':json.loads((p/'RECORD_AUDIT.json').read_text()),
    'files':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    'not_real_rollout_evidence':True},indent=2)+'\n')
PY
