#!/usr/bin/env bash
set -euo pipefail
AB_PILOT_ROOT=/data/code/FastWAM/audit_runs/ab_video_kv_pruning_robotwin_20261010_v1
AB_PILOT_OUTPUT="$AB_PILOT_ROOT/results_v1"
if [[ "${AB_PILOT_TIMED:-0}" != 1 ]]; then
  [[ ! -e "$AB_PILOT_OUTPUT" && ! -e "$AB_PILOT_ROOT/worker_v1.log" ]]
  export AB_PILOT_TIMED=1
  set +e
  timeout --signal=TERM --kill-after=30s 14400 bash "$0" > "$AB_PILOT_ROOT/worker_v1.log" 2>&1
  AB_PILOT_STATUS=$?
  set -e
  if [[ "$AB_PILOT_STATUS" != 0 ]]; then
    mkdir -p "$AB_PILOT_OUTPUT"
    printf '\nWorker exited with status %s. Inspect worker_v1.log and unit_tests_v1.log; this attempt is incomplete.\n' "$AB_PILOT_STATUS" >> "$AB_PILOT_OUTPUT/FAILURES.md"
  fi
  exit "$AB_PILOT_STATUS"
fi
AB_PILOT_SOURCE="$AB_PILOT_ROOT/worktree"
AB_PILOT_DRIVER="$AB_PILOT_SOURCE/experiments/ab_video_kv"
AB_PILOT_ASSETS=/share/L202500128/ckpt/MemoryWAM
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FASTWAM_AUDIT_SOURCE="$AB_PILOT_SOURCE"
export DIFFSYNTH_MODEL_BASE_PATH="$AB_PILOT_ASSETS/models"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/ab-pilot-mpl
export PYTHONPATH="/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1/deps_numpy126:$AB_PILOT_DRIVER:$AB_PILOT_SOURCE/src:$AB_PILOT_SOURCE/audit"
export HF_HOME="$(mktemp -d /tmp/robotwin-ab-hf.XXXXXX)"
cd "$AB_PILOT_SOURCE"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,uuid --format=csv
/data/code/FastWAM/.venv/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print(torch.__version__, torch.cuda.get_device_name(0), flush=True)'
cd "/data/code/FastWAM/audit_runs/ab_video_kv_pruning_20261010_v1/provided/fastwam_ab_pruning"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_ab_select > "$AB_PILOT_ROOT/unit_tests_v1.log" 2>&1
cat "$AB_PILOT_ROOT/unit_tests_v1.log"
cd "$AB_PILOT_SOURCE"
/data/code/FastWAM/.venv/bin/python -u "$AB_PILOT_DRIVER/run_pilot.py" --output "$AB_PILOT_OUTPUT"
