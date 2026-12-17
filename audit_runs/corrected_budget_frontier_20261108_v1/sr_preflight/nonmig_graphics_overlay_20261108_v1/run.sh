#!/usr/bin/env bash
set -euo pipefail
RENDER_ALL_ROOT=/data/code/FastWAM/audit_runs/corrected_budget_frontier_20261108_v1/sr_preflight/nonmig_graphics_overlay_20261108_v1
RENDER_ALL_DEPS=/data/code/FastWAM/data/robotwin_h64_assets
export NVIDIA_DRIVER_CAPABILITIES=all
RENDER_GRAPHICS=/data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/graphics_overlay
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:$RENDER_GRAPHICS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$RENDER_GRAPHICS/nvidia_icd.json"
export VK_DRIVER_FILES="$RENDER_GRAPHICS/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$RENDER_GRAPHICS/10_nvidia.json"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONPATH="$RENDER_ALL_DEPS/runtime_numpy126_v1:$RENDER_ALL_DEPS/runtime_extra_deps_v1:$RENDER_ALL_DEPS/runtime_deps_v1/rmbench_eval_deps:$RENDER_ALL_DEPS/runtime_deps_v1/curobo-v0.7.8/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
python "$RENDER_ALL_ROOT/check_visibility.py"
python /data/code/FastWAM/scripts/diagnose_robotwin_render.py \
  --robotwin-root /data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1/robotwin_root \
  --output "$RENDER_ALL_ROOT/renderer"
