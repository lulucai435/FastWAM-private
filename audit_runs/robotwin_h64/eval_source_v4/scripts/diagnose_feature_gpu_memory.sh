#!/usr/bin/env bash
set -euo pipefail

OUTPUT="${1:?diagnostic output path required}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

{
  date --iso-8601=seconds
  sha256sum "$0"
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,compute_mode,uuid --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv || true
  /data/code/FastWAM/.venv/bin/python - <<'PY'
import json
import torch

assert torch.cuda.is_available()
free_bytes, total_bytes = torch.cuda.mem_get_info()
print(json.dumps({
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "visible_devices": torch.cuda.device_count(),
    "free_bytes": free_bytes,
    "total_bytes": total_bytes,
}))
PY
} 2>&1 | tee "$OUTPUT"
