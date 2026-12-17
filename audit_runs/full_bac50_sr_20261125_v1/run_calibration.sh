#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
case "${1:-}" in
    --check|--seal|--assemble|--help)
        exec "$root/../../.venv/bin/python" -B "$root/calibration/collect.py" "$@";;
    *)
        runtime="${FASTWAM_BAC_RUNTIME_ENV:-$root/../task_terminal97_compare_v1/runtime_env.sh}"
        exec bash "$runtime" "$root/calibration/collect.py" "$@";;
esac
