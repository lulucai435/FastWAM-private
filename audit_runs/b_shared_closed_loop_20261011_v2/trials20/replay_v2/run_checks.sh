#!/usr/bin/env bash
set -euo pipefail
AB_REPLAY=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/replay_v2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_REPLAY/checks.log" 2>&1
cd "$AB_REPLAY"
/data/code/FastWAM/.venv/bin/python -m unittest -v test_replay
/data/code/FastWAM/.venv/bin/python audit_inputs.py
