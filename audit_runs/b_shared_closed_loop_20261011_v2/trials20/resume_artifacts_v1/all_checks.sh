#!/usr/bin/env bash
set -euo pipefail
AB_TRIALS=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2/trials20
bash "$AB_TRIALS/resume_artifacts_v1/checks.sh"
bash "$AB_TRIALS/scene_fixed_v3/reporting_v3/checks.sh"
