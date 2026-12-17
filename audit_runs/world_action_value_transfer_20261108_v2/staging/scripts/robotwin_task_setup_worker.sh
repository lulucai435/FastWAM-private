#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 30m bash "${BASH_SOURCE[0]}" --bounded
fi
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -f /lib/x86_64-linux-gnu/libffi.so.7
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
elif [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
else
  echo 'Installed NVIDIA Vulkan ICD missing' >&2
  exit 1
fi
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export TASK_PROBE_ASSETS=/data/code/FastWAM/data/robotwin_h64_assets
export PYTHONPATH="${TASK_PROBE_ASSETS}/runtime_numpy126_v1:${TASK_PROBE_ASSETS}/runtime_extra_deps_v1:${TASK_PROBE_ASSETS}/runtime_deps_v1/rmbench_eval_deps:${TASK_PROBE_ASSETS}/runtime_deps_v1/curobo-v0.7.8/src"
export TASK_PROBE_SOURCE=/data/code/FastWAM/audit_runs/robotwin_h64/eval_source_v4
export TASK_PROBE_OUTPUT=/data/code/FastWAM/audit_runs/robotwin_h64/gpu_task_setup_v1_spot
export TASK_PROBE_DRIVER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/fastwam-task-probe-extensions.XXXXXX)"
export MPLCONFIGDIR="$(mktemp -d /tmp/fastwam-task-probe-mpl.XXXXXX)"
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export PYTHONFAULTHANDLER=1
ulimit -c 0
test ! -e "${TASK_PROBE_OUTPUT}"
mkdir "${TASK_PROBE_OUTPUT}"
exec > >(tee "${TASK_PROBE_OUTPUT}/console.log") 2>&1
cd "${TASK_PROBE_DRIVER}"
python scripts/snapshot_refinement_source.py --verify "${TASK_PROBE_DRIVER}"
python scripts/snapshot_refinement_source.py --verify "${TASK_PROBE_SOURCE}"
python - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from verify_robotwin_eval_extras import verify_record
assets = Path(os.environ['TASK_PROBE_ASSETS'])
numpy_files = verify_record(assets / 'runtime_numpy126_v1',
    'f51fff5450e699a618f37f06f04504942461dbecad297af0209d7e57f78a5d31',
    record_relative='numpy-1.26.4.dist-info/RECORD')
h5py_files = verify_record(assets / 'runtime_extra_deps_v1',
    '432af7cddaba98010c3b19641aab752aa6b80827488dccc86ffe8ab52016b6bf')
import numpy as np
assert np.__version__ == '1.26.4'
assert Path(np.__file__).resolve().is_relative_to(assets / 'runtime_numpy126_v1')
print(json.dumps(dict(numpy_files_verified=numpy_files, h5py_files_verified=h5py_files)))
PY
python -u scripts/check_robotwin_planner_cpu.py --output "${TASK_PROBE_OUTPUT}/planner_cpu.json"
python -u scripts/diagnose_robotwin_render.py \
  --robotwin-root "${TASK_PROBE_SOURCE}/third_party/RoboTwin" --output "${TASK_PROBE_OUTPUT}/render"
for condition in demo_clean demo_randomized; do
  python -u scripts/check_robotwin_task_setup.py \
    --robotwin-root "${TASK_PROBE_SOURCE}/third_party/RoboTwin" \
    --condition "${condition}" --seed 42 --output "${TASK_PROBE_OUTPUT}/${condition}"
done
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['TASK_PROBE_OUTPUT'])
results = {name: json.loads((root / name / 'result.json').read_text())
           for name in ('demo_clean', 'demo_randomized')}
assert all(r['passed'] and r['full_task_initialized'] and not r['policy_loaded'] for r in results.values())
result = dict(passed=True, conditions=results, policy_loaded=False,
              policy_rollouts=0, policy_quality_verified=False, expert_admission_verified=False)
with (root / 'TASK_SETUP_PASSED.json').open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
print(json.dumps(result))
PY
