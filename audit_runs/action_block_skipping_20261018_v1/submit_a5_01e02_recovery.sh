#!/usr/bin/env bash
set -euo pipefail
# Run only after authorization of the concrete one-GPU, <=3-hour audit.
SCO_BIN=/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco
"$SCO_BIN" --profile loop acp jobs create \
  --workspace-name share-space-01e \
  --aec2-name computing-cluster-01e-02 \
  --job-name fastwam-block-skipping-20261018-v1-a5-01e02-recovery \
  --container-image-url registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506 \
  --training-framework pytorch \
  --worker-spec N6lS.Iu.I10.1.8c128g --worker-nodes 1 \
  --priority NORMAL --quota-type spot \
  --enable-fault-tolerance=false --retry-times 0 \
  --storage-mount '01995896-d54c-7816-90b3-0ce73bce9936/L202500128:/data,01995896-d54c-7816-90b3-0ce73bce9936/share-folder:/share' \
  --env NVIDIA_DRIVER_CAPABILITIES:all \
  --command 'timeout --signal=TERM --kill-after=60s 10800 bash /data/code/FastWAM/audit_runs/action_block_skipping_20261018_v1/worker_recovery.sh a5_01e02_recovery'
