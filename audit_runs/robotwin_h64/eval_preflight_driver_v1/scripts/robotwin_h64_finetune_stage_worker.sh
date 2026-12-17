#!/usr/bin/env bash
set -euo pipefail
# Bound preparation, 100 training updates, checkpoint IO, and verification together.
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 8h bash "${BASH_SOURCE[0]}" --bounded
fi
: "${H64_SOURCE_ARCHIVE:?}"
: "${H64_SOURCE_SHA256:?}"
: "${H64_PREFLIGHT_OUTPUT:?}"
: "${FASTWAM_ROBOTWIN_INIT_CHECKPOINT:?}"
: "${H64_INIT_CHECKPOINT_SHA256:?}"
: "${FASTWAM_ROBOTWIN_DATA:?}"
: "${FASTWAM_ROBOTWIN_STATS:?}"
test ! -e "${H64_PREFLIGHT_OUTPUT}"
test "$(sha256sum "${H64_SOURCE_ARCHIVE}" | cut -d ' ' -f 1)" = "${H64_SOURCE_SHA256}"
test "$(sha256sum "${FASTWAM_ROBOTWIN_INIT_CHECKPOINT}" | cut -d ' ' -f 1)" = "${H64_INIT_CHECKPOINT_SHA256}"
worker_source="$(mktemp -d /tmp/fastwam-h64-finetune-stage1.XXXXXX)"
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
record = dict(gpu_name=torch.cuda.get_device_name(0), gpu_count=1,
              gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
              torch_version=torch.__version__, cuda_version=torch.version.cuda,
              source_sha256=os.environ['H64_SOURCE_SHA256'],
              initialization_sha256=os.environ['H64_INIT_CHECKPOINT_SHA256'])
(Path(os.environ['H64_PREFLIGHT_OUTPUT'])/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
PY
python scripts/validate_robotwin_h64_data.py \
  --dataset "${FASTWAM_ROBOTWIN_DATA}" --stats "${FASTWAM_ROBOTWIN_STATS}" \
  --output "${H64_PREFLIGHT_OUTPUT}/data_validation.json"
accelerate launch --config_file scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml \
  --num_processes 1 scripts/train.py \
  task=robotwin_uncond_3cam_384_h64_finetune wandb.enabled=false \
  "output_dir=${H64_PREFLIGHT_OUTPUT}/train" max_steps=100 save_every=50 \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/train_console.log"
python scripts/verify_robotwin_h64_finetune_stage.py --root "${H64_PREFLIGHT_OUTPUT}" \
  --checkpoint "${FASTWAM_ROBOTWIN_INIT_CHECKPOINT}"
echo "H64 100-step fine-tuning stage completed; policy quality evaluation remains pending."
