#!/usr/bin/env bash
set -euo pipefail
AB_AUDIT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20/integrity_20261012
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec > "$AB_AUDIT/worker.log" 2>&1
/data/code/FastWAM/.venv/bin/python "$AB_AUDIT/audit.py"
