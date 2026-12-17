#!/usr/bin/env bash
set -euo pipefail
stage="$(cd "$(dirname "$0")" && pwd)"
exec /data/code/FastWAM/.venv/bin/python -B "$stage/runner.py" "$@"
