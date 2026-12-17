#!/usr/bin/env bash
set -euo pipefail
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH=/data/code/FastWAM/configs/libero_runtime
export DIFFSYNTH_MODEL_BASE_PATH=/data/ckpt/FastWAM/models DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MESA_SHADER_CACHE_DIR=/tmp/fastwam-phase2-mesa
export MPLCONFIGDIR=/tmp/fastwam-phase2-mpl TOKENIZERS_PARALLELISM=false
ROOT="${FASTWAM_PROJECT_ROOT:?}";OUT="${FASTWAM_PHASE2_OUTPUT:?}";PY=/data/code/FastWAM/.venv/bin/python
export PYTHONPATH="/data/code/FastWAM/third_party/LIBERO:${ROOT}/src:${ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT}";exec > >(tee -a "${OUT}/run.log") 2>&1;cd "${ROOT}"
cp SOURCE_MANIFEST.json "${OUT}/SOURCE_MANIFEST.json";"${PY}" scripts/snapshot_refinement_source.py --verify "${ROOT}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
"${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))'
MANIFEST="${ROOT}/audit_runs/local_integration_error_20260916_v1/sample_manifest.json"
"${PY}" experiments/libero/run_adaptive_replay_gpu.py --manifest "${MANIFEST}" --output "${OUT}/preflight" --preflight
"${PY}" - <<'PY'
import csv,os
p=os.environ['FASTWAM_PHASE2_OUTPUT'];rows=list(csv.DictReader(open(p+'/preflight/preflight_runtime.csv')))
assert len(rows)==4
assert all(int(row['estimator_extra_nfe'])==0 for row in rows)
assert max(int(row['adaptive_nfe']) for row in rows)<64
estimate=sum(float(row['wall_seconds']) for row in rows)/4*72
assert estimate<6000,(estimate,'projected full run exceeds 100 minutes')
print('Projected 72-state seconds',estimate,'preflight NFE',[row['adaptive_nfe'] for row in rows])
PY
"${PY}" experiments/libero/run_adaptive_replay_gpu.py --manifest "${MANIFEST}" --output "${OUT}/raw"
"${PY}" experiments/libero/finalize_adaptive_replay.py --raw "${OUT}/raw" --output "${OUT}/adaptive_replay" --phase1-summary /data/ckpt/FastWAM/audits/20260916_local_integration_error_v6/local_error_audit/audit_summary.csv
"${PY}" experiments/libero/verify_adaptive_replay.py --raw "${OUT}/raw" --output "${OUT}/adaptive_replay"
test -s "${OUT}/adaptive_replay/VERIFICATION.json"
