#!/usr/bin/env bash
set -eu
cd /data/code/FastWAM/audit_runs/block_prelift150_20261128_v1
sample_resources() {
    while true; do
        date -Is
        for path in /sys/fs/cgroup/memory.{current,max,events} /sys/fs/cgroup/memory/memory.{usage_in_bytes,limit_in_bytes,failcnt}; do
            if [[ -r "$path" ]]; then
                echo "$path"
                cat "$path"
            fi
        done
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader || true
        sleep 30
    done
}
sample_resources >>job/resources.log 2>&1 &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
bash worker.sh
