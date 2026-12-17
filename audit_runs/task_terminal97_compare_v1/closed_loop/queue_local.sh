#!/usr/bin/env bash
set -euo pipefail
pilot="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
calib="$(dirname "$pilot")"
mkdir -p "$pilot/jobs"
exec 9>"$pilot/jobs/queue.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$pilot/jobs/EXIT_CODE"' EXIT
echo "WAITING_FOR_OFFLINE_TASK97_EVALUATION"
wait_until=$((SECONDS+111600))
until [[ -s "$calib/COMPLETE.json" ]]; do
    if [[ -s "$calib/jobs/GPU_EXIT_CODE" && $(<"$calib/jobs/GPU_EXIT_CODE") != 0 ]]; then
        echo "Offline calibration exited with an error"
        exit 1
    fi
    [[ "$SECONDS" -lt "$wait_until" ]] || exit 1
    sleep 30
done
exec 8<"$calib/jobs/gpu_queue.lock"
flock -w 60 -x 8
export ROLLOUT_ATTEMPT=local_01
export CUDA_VISIBLE_DEVICES=0
cd "$pilot"
bash "$pilot/runtime_env.sh" -c 'import subprocess; used=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).splitlines(); assert len(used)==1 and int(used[0])<600,used'
bash "$pilot/runtime_env.sh" "$pilot/prepare.py"
timeout --signal=TERM --kill-after=60s 86400 bash "$pilot/runtime_env.sh" "$pilot/runner.py"
