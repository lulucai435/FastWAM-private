#!/usr/bin/env bash
set -euo pipefail

jobs_dir=$(cd "$(dirname "$0")" && pwd)
all50_dir=$(dirname "$jobs_dir")
audits_dir=$(dirname "$all50_dir")
pilot_dir="$audits_dir/task_terminal97_compare_v1/closed_loop"
python="$audits_dir/../.venv/bin/python"
export NVIDIA_DRIVER_CAPABILITIES=all
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec 7>>"$jobs_dir/paired_resume.lock"
flock -n 7 || exit 0
date -Is
"$python" -B "$all50_dir/local_queue.py"
if [[ ! -f "$pilot_dir/jobs/COMPLETE.json" ]]; then
    if ! bash "$pilot_dir/queue_local.sh"; then
        "$python" -B "$pilot_dir/jobs/reconcile_completion.py" --commit
    fi
fi
date -Is
