#!/usr/bin/env bash
set -euo pipefail
: "${H64_SOURCE_ARCHIVE:?}"
: "${H64_SOURCE_SHA256:?}"
: "${H64_PREFLIGHT_OUTPUT:?}"
: "${H64_OPTIMIZER_OFFLOAD:=none}"
case "${H64_OPTIMIZER_OFFLOAD}" in none|cpu) ;; *) exit 2 ;; esac
test ! -e "${H64_PREFLIGHT_OUTPUT}"
test "$(sha256sum "${H64_SOURCE_ARCHIVE}" | cut -d ' ' -f 1)" = "${H64_SOURCE_SHA256}"
worker_source="$(mktemp -d /tmp/fastwam-h64-batch-probe.XXXXXX)"
tar --no-same-owner --no-same-permissions -xzf "${H64_SOURCE_ARCHIVE}" -C "${worker_source}"
mkdir "${H64_PREFLIGHT_OUTPUT}"
cd "${worker_source}"
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export PYTHONPATH="${worker_source}/src:${worker_source}${PYTHONPATH:+:${PYTHONPATH}}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4
export MAX_JOBS=4
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv | tee "${H64_PREFLIGHT_OUTPUT}/hardware.csv"
python - <<'PY'
import json, os, torch
from pathlib import Path
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
record = dict(gpu_name=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(),
              gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
              torch_version=torch.__version__, cuda_version=torch.version.cuda,
              source_sha256=os.environ['H64_SOURCE_SHA256'])
(Path(os.environ['H64_PREFLIGHT_OUTPUT'])/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
PY
# Each phase is finite; no automatic Spot restart or unbounded OOM retry.
timeout --signal=TERM --kill-after=30s 30m python -u scripts/robotwin_h64_batch_probe.py prepare \
  --output "${H64_PREFLIGHT_OUTPUT}" 2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/prepare_console.log"
timeout --signal=TERM --kill-after=30s 150m python -u scripts/robotwin_h64_batch_probe.py sweep \
  --output "${H64_PREFLIGHT_OUTPUT}" --optimizer-offload "${H64_OPTIMIZER_OFFLOAD}" \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/sweep_console.log"
