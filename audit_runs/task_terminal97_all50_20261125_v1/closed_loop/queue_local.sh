#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
mkdir -p jobs
exec 9>jobs/queue.lock
flock -n 9 || { echo 'The local table comparison queue already has an owner' >&2; exit 1; }
py=/data/code/FastWAM/.venv/bin/python
"$py" -B prepare.py
"$py" -B analyze.py
export ROLLOUT_ATTEMPT="$(date -u +%Y%m%dT%H%M%SZ)_$$"
mapfile -t tasks < <("$py" -c 'from common import protocol; print(*protocol()["tasks"], sep="\n")')
[[ ${#tasks[@]} == 50 ]]
failed=()
for task in "${tasks[@]}"; do
    if ! bash runtime_env.sh runner.py "$task"; then
        failed+=("$task")
    fi
done
if ((${#failed[@]})); then
    echo "Local table comparison incomplete, failed tasks: ${failed[*]}" >&2
    exit 1
fi
"$py" -B analyze.py --verify-complete
