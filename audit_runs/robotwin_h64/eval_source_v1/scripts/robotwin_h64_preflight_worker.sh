#!/usr/bin/env bash
set -euo pipefail

# A finite, one-GPU job. Required paths are supplied by the reviewed submission.
: "${H64_SOURCE_ARCHIVE:?}"
: "${H64_SOURCE_SHA256:?}"
: "${H64_PREFLIGHT_OUTPUT:?}"
: "${FASTWAM_ROBOTWIN_DATA:?}"
: "${FASTWAM_ROBOTWIN_STATS:?}"
: "${FASTWAM_ACTION_BACKBONE:?}"
: "${DIFFSYNTH_MODEL_BASE_PATH:?}"
test ! -e "${H64_PREFLIGHT_OUTPUT}"
test -f "${FASTWAM_ROBOTWIN_DATA}/meta/info.json"
test -f "${FASTWAM_ROBOTWIN_STATS}"
test -f "${FASTWAM_ACTION_BACKBONE}"
test "$(sha256sum "${H64_SOURCE_ARCHIVE}" | cut -d ' ' -f 1)" = "${H64_SOURCE_SHA256}"

worker_source="$(mktemp -d /tmp/fastwam-h64-preflight.XXXXXX)"
tar --no-same-owner --no-same-permissions -xzf "${H64_SOURCE_ARCHIVE}" -C "${worker_source}"
mkdir -p "${H64_PREFLIGHT_OUTPUT}"
cd "${worker_source}"
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export PYTHONPATH="${worker_source}/src:${worker_source}${PYTHONPATH:+:${PYTHONPATH}}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4
export MAX_JOBS=4
export FASTWAM_TEXT_CACHE="${H64_PREFLIGHT_OUTPUT}/text_cache"

nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv | tee "${H64_PREFLIGHT_OUTPUT}/hardware.csv"
python - <<'PY'
import json
import os
from pathlib import Path
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
record = dict(torch_version=torch.__version__, cuda_version=torch.version.cuda,
              gpu_name=torch.cuda.get_device_name(0),
              gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
              source_archive=os.environ['H64_SOURCE_ARCHIVE'],
              source_sha256=os.environ['H64_SOURCE_SHA256'])
(Path(os.environ['H64_PREFLIGHT_OUTPUT']) / 'runtime.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
PY

python scripts/validate_robotwin_h64_data.py \
  --dataset "${FASTWAM_ROBOTWIN_DATA}" --stats "${FASTWAM_ROBOTWIN_STATS}" \
  --output "${H64_PREFLIGHT_OUTPUT}/data_validation.json"

common=(
  task=robotwin_uncond_3cam_384_h64_1e-4
  "data.train.dataset_dirs=[${FASTWAM_ROBOTWIN_DATA}]"
  "data.val.dataset_dirs=[${FASTWAM_ROBOTWIN_DATA}]"
  "data.train.pretrained_norm_stats=${FASTWAM_ROBOTWIN_STATS}"
  "data.val.pretrained_norm_stats=${FASTWAM_ROBOTWIN_STATS}"
  "data.train.text_embedding_cache_dir=${FASTWAM_TEXT_CACHE}"
  "data.val.text_embedding_cache_dir=${FASTWAM_TEXT_CACHE}"
  "model.action_dit_pretrained_path=${FASTWAM_ACTION_BACKBONE}"
)
python scripts/precompute_text_embeds.py "${common[@]}" +overwrite=false
accelerate launch --config_file scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml \
  --num_processes 1 scripts/train.py "${common[@]}" \
  "output_dir=${H64_PREFLIGHT_OUTPUT}/train" batch_size=1 num_workers=1 \
  max_steps=2 save_every=0 eval_every=0 log_every=1 wandb.enabled=false \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/train_console.log"

test -s "${H64_PREFLIGHT_OUTPUT}/train/checkpoints/weights/step_000002.pt"
test -s "${H64_PREFLIGHT_OUTPUT}/train/checkpoints/state/step_000002/trainer_state.json"

# A separate output proves resume uses full optimizer/loop state, not just weights.
accelerate launch --config_file scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml \
  --num_processes 1 scripts/train.py "${common[@]}" \
  "output_dir=${H64_PREFLIGHT_OUTPUT}/resume" \
  "resume=${H64_PREFLIGHT_OUTPUT}/train/checkpoints/state/step_000002" \
  batch_size=1 num_workers=1 max_steps=3 save_every=0 eval_every=0 log_every=1 wandb.enabled=false \
  2>&1 | tee "${H64_PREFLIGHT_OUTPUT}/resume_console.log"
test -s "${H64_PREFLIGHT_OUTPUT}/resume/checkpoints/weights/step_000003.pt"
test -s "${H64_PREFLIGHT_OUTPUT}/resume/checkpoints/state/step_000003/trainer_state.json"
python - <<'PY'
import json
import math
import os
from pathlib import Path
import re
root = Path(os.environ['H64_PREFLIGHT_OUTPUT'])
for phase, expected_steps in (('train', [1, 2]), ('resume', [3])):
    log = (root / f'{phase}_console.log').read_text()
    records = re.findall(r'\[train\] epoch=\d+ step=(\d+)/\d+ loss=(\S+)', log)
    assert [int(step) for step, _ in records] == expected_steps, (phase, records)
    assert all(math.isfinite(float(loss)) for _, loss in records), (phase, records)
    state = json.loads((root / phase / f'checkpoints/state/step_{expected_steps[-1]:06d}/trainer_state.json').read_text())
    assert state['global_step'] == expected_steps[-1], state
(root / 'PREFLIGHT_PASSED.json').write_text(json.dumps(dict(
    passed=True, training_steps=[1, 2], resumed_steps=[3],
    scope='single-GPU microbatch-1 CPU-optimizer-offload smoke only',
    exact_scale_preflight_passed=False), indent=2) + '\n')
PY
echo "H64 single-GPU preflight completed; formal training and simulator evaluation remain pending."
