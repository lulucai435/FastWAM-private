#!/usr/bin/env bash
set -euo pipefail
AB_TRIALS=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
AB_METHOD="$1"
AB_SHARD="$2"
AB_ATTEMPT="$3"
/data/code/FastWAM/.venv/bin/python "$AB_TRIALS/resume_artifacts_v1/prepare_robotwin.py" "$AB_METHOD" "$AB_SHARD" "$AB_ATTEMPT"
exec bash "$AB_TRIALS/scene_fixed_v3/run_worker.sh" robotwin formal "$AB_ATTEMPT" "$AB_METHOD" "$AB_SHARD"
