#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd -P)
if (($# == 0)); then set -- all; fi
case "$1" in
    all|collect)
        exec bash "$root/../task_terminal97_compare_v1/runtime_env.sh" "$root/calibrate.py" "$@"
        ;;
    *)
        exec "$root/../../.venv/bin/python" -B "$root/calibrate.py" "$@"
        ;;
esac
