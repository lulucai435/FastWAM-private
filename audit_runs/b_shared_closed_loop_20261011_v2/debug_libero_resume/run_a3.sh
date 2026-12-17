#!/usr/bin/env bash
set -euo pipefail
AB_DEBUG_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
mkdir -p "$AB_DEBUG_ROOT/debug_libero_resume/a3"
exec > "$AB_DEBUG_ROOT/debug_libero_resume/a3/worker.log" 2>&1
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/data/code/FastWAM/.deps/osmesa/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LIBERO_CONFIG_PATH="$AB_DEBUG_ROOT/libero_source/configs/libero_runtime"
export PYTHONPATH=/data/code/FastWAM/third_party/LIBERO
/data/code/FastWAM/.venv/bin/python "$AB_DEBUG_ROOT/debug_libero_resume/reproduce_a3.py"
