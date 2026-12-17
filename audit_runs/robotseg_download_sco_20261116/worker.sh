#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
ROOT=/data/code/FastWAM/audit_runs/robotseg_download_sco_20261116
SPLIT=${1:?test or train required}
[[ "$SPLIT" == test || "$SPLIT" == train ]]
mkdir -p "$ROOT/$SPLIT"
exec > >(tee -a "$ROOT/$SPLIT/worker.log") 2>&1
echo "START $(date --iso-8601=seconds) split=$SPLIT host=$(hostname)"
exec timeout --signal=TERM --kill-after=60s 1209600 \
  /data/code/FastWAM/.venv/bin/python -u "$ROOT/download.py" "$SPLIT"
