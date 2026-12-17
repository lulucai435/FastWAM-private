#!/usr/bin/env bash
set -euo pipefail
if [[ "${N1_REFINEMENT_TIMED:-0}" != 1 ]]; then
  export N1_REFINEMENT_TIMED=1
  exec timeout --signal=TERM --kill-after=30s 14400 bash "$0"
fi
PR_ROOT=/data/code/FastWAM/audit_runs/n1_refinement_20260922_v1
PR_HARNESS="${PR_ROOT}/frozen_v1"
PR_SHARED=/data/code/FastWAM/audit_runs/previous_action_refinement_20260922_v1/frozen_v1
PR_SOURCE=/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2
PR_ASSETS=/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets
PR_OUTPUT=/data/ckpt/FastWAM/audits/20260922_n1_refinement_v1
test ! -e "${PR_OUTPUT}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LIBERO_CONFIG_PATH="${PR_SOURCE}/configs/libero_runtime"
export DIFFSYNTH_MODEL_BASE_PATH="${PR_ASSETS}/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MESA_SHADER_CACHE_DIR=/tmp/fastwam-n1-refinement-mesa
export MPLCONFIGDIR=/tmp/fastwam-n1-refinement-mpl
export TORCHINDUCTOR_CACHE_DIR=/tmp/fastwam-n1-refinement-inductor
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONPATH="${PR_HARNESS}:${PR_SHARED}:${PR_SOURCE}:${PR_SOURCE}/src:${PR_SOURCE}/experiments/libero:/data/code/FastWAM/third_party/LIBERO"
cd "${PR_SOURCE}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.device_count()==1'
/data/code/FastWAM/.venv/bin/python -u "${PR_HARNESS}/run_n1_refinement.py" \
  --source "${PR_SOURCE}" --shared "${PR_SHARED}" --assets "${PR_ASSETS}" --inputs "${PR_HARNESS}/BASELINE_INPUTS.json" --output "${PR_OUTPUT}" \
  2>&1 | tee "${PR_ROOT}/worker_v1.log"
/data/code/FastWAM/.venv/bin/python "${PR_HARNESS}/analyze_n1_refinement.py" \
  --inputs "${PR_HARNESS}/BASELINE_INPUTS.json" --output "${PR_OUTPUT}"
