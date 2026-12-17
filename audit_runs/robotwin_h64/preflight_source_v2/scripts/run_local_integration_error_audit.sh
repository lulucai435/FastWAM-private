#!/usr/bin/env bash
set -euo pipefail
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH=/data/code/FastWAM/configs/libero_runtime DIFFSYNTH_MODEL_BASE_PATH=/data/ckpt/FastWAM/models DIFFSYNTH_SKIP_DOWNLOAD=true MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-local-error-mesa MPLCONFIGDIR=/tmp/fastwam-local-error-mpl TOKENIZERS_PARALLELISM=false
ROOT="${FASTWAM_PROJECT_ROOT:?}"; OUT="${FASTWAM_LOCAL_ERROR_OUTPUT:?}"; PY=/data/code/FastWAM/.venv/bin/python
export PYTHONPATH="/data/code/FastWAM/third_party/LIBERO:${ROOT}/src:${ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT}";exec > >(tee -a "${OUT}/run.log") 2>&1;cd "${ROOT}"
cp SOURCE_MANIFEST.json "${OUT}/SOURCE_MANIFEST.json";"${PY}" scripts/snapshot_refinement_source.py --verify "${ROOT}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv;"${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(0))'
MANIFEST="${ROOT}/audit_runs/local_integration_error_20260916_v1/sample_manifest.json"
"${PY}" experiments/libero/run_local_integration_error_gpu.py --manifest "${MANIFEST}" --output "${OUT}/preflight" --preflight
"${PY}" - <<'PY'
import csv,os
p=os.environ['FASTWAM_LOCAL_ERROR_OUTPUT'];r=list(csv.DictReader(open(p+'/preflight/preflight_runtime.csv')))
estimate=sum(float(x['wall_seconds']) for x in r)/4*72
assert estimate<6300,(estimate,'projected full run exceeds 105 minutes')
print('Projected 72-state seconds',estimate)
PY
"${PY}" experiments/libero/run_local_integration_error_gpu.py --manifest "${MANIFEST}" --output "${OUT}/raw"
"${PY}" experiments/libero/finalize_local_integration_error.py --raw "${OUT}/raw" --output "${OUT}/local_error_audit"
"${PY}" experiments/libero/verify_local_integration_error.py --raw "${OUT}/raw" --audit "${OUT}/local_error_audit"
test -s "${OUT}/local_error_audit/VERIFICATION.json"
