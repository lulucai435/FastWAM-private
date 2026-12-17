#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 4h bash "${BASH_SOURCE[0]}" --bounded "$@"
fi
shift
SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="${1:?output path required}"
ROOT="$(dirname "$SOURCE")"
export FASTWAM_L3_EVAL_SOURCE=/data/code/FastWAM/audit_runs/robotwin_h64/eval_source_v4
ASSETS=/data/code/FastWAM/data/robotwin_h64_assets
export FASTWAM_L3_CHECKPOINT="$ASSETS/release/robotwin_uncond_3cam_384.pt"
export FASTWAM_L3_STATS="$ASSETS/release/robotwin_uncond_3cam_384_dataset_stats.json"
test ! -e "$OUTPUT"
test -s "$ROOT/causal_analysis_v1/CAUSAL_COMPLETE.json"
test -s "$ROOT/profile_analysis_v1/PROFILE_COMPLETE.json"
test -s "$FASTWAM_L3_EVAL_SOURCE/SOURCE_MANIFEST.json"
test "$(sha256sum "$ROOT/profile_analysis_v1/candidate_video_heads.json" | cut -d' ' -f1)" = 2325a10bdadd514c54b6a28de5ad26139f0c87ee18b9961b6b49be420fd22c1d
test "$(sha256sum "$ROOT/profile_analysis_v1/candidate_action_heads.json" | cut -d' ' -f1)" = be2fc7c56608634ad40cb98a3b9560121fc1ea5d2c8a1959197ffdcc483e3043
test "$(sha256sum "$ROOT/gpu_causal_pilot_v1/random_controls.json" | cut -d' ' -f1)" = "$(cat "$SOURCE/random_controls.sha256")"
export PATH="/data/code/FastWAM/.venv/bin:$PATH"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
else
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
test -f "$VK_ICD_FILENAMES"
export PYTHONPATH="$ASSETS/runtime_numpy126_v1:$ASSETS/runtime_extra_deps_v1:$ASSETS/runtime_deps_v1/rmbench_eval_deps:$ASSETS/runtime_deps_v1/curobo-v0.7.8/src:$FASTWAM_L3_EVAL_SOURCE/src:$FASTWAM_L3_EVAL_SOURCE:$SOURCE"
export DIFFSYNTH_MODEL_BASE_PATH=/share/L202500128/ckpt/MemoryWAM/models
export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/fastwam-l3-extensions.XXXXXX)"
export HF_HOME="$(mktemp -d /tmp/fastwam-l3-hf.XXXXXX)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=4
export MAX_JOBS=4
ulimit -c 0
python - "$SOURCE" <<'PY'
import hashlib, json, sys
from pathlib import Path
source=Path(sys.argv[1]); manifest=json.loads((source/'SOURCE_MANIFEST.json').read_text())
for rel,digest in manifest['files'].items():
    assert hashlib.sha256((source/rel).read_bytes()).hexdigest()==digest,rel
print('L3 source verified',len(manifest['files']),flush=True)
PY
python -c 'import torch,numpy; print("cuda",torch.cuda.is_available(),torch.cuda.get_device_name(0),"numpy",numpy.__version__,flush=True)'
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv
mkdir "$OUTPUT"
cd "$FASTWAM_L3_EVAL_SOURCE/third_party/RoboTwin"
for variant in full nonpreferred preferred random_nonpreferred; do
  python -u "$SOURCE/eval_driver.py" --variant "$variant" --task click_alarmclock \
    --task-config demo_randomized --episodes 1 --output "$OUTPUT/$variant" \
    2>&1 | tee "$OUTPUT/$variant.log"
done
python "$SOURCE/verify_pilot.py" "$OUTPUT"
