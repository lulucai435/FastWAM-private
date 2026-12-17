#!/usr/bin/env bash
set -euo pipefail
# Bound preparation, training, checkpoint IO, and resume together.
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 90m bash "${BASH_SOURCE[0]}" --bounded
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
worker_source="$(mktemp -d /tmp/fastwam-h64-finetune-preflight.XXXXXX)"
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
common=(task=robotwin_uncond_3cam_384_h64_finetune wandb.enabled=false save_every=0)
accelerate launch --config_file scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml \
  --num_processes 1 scripts/train.py "${common[@]}" \
  "output_dir=${H64_PREFLIGHT_OUTPUT}/train" max_steps=2 \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/train_console.log"
test -s "${H64_PREFLIGHT_OUTPUT}/train/initialization.json"
accelerate launch --config_file scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml \
  --num_processes 1 scripts/train.py "${common[@]}" \
  "output_dir=${H64_PREFLIGHT_OUTPUT}/resume" max_steps=3 init_checkpoint=null \
  "resume=${H64_PREFLIGHT_OUTPUT}/train/checkpoints/state/step_000002" \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/resume_console.log"
python - <<'PY'
import json, os
from pathlib import Path
root=Path(os.environ['H64_PREFLIGHT_OUTPUT'])
record=json.loads((root/'train/initialization.json').read_text())
assert record['loaded_before_optimizer'] is True
assert record['optimizer_restored'] is False
assert Path(record['checkpoint']) == Path(os.environ['FASTWAM_ROBOTWIN_INIT_CHECKPOINT']).resolve()
assert set(record['sections']) == {'mot', 'proprio_encoder'}
assert not (root/'resume/initialization.json').exists()
PY
python scripts/verify_robotwin_h64_preflight.py --root "${H64_PREFLIGHT_OUTPUT}"
echo "H32-to-H64 warm-start preflight completed; long training and policy evaluation remain pending."
