#!/usr/bin/env bash
set -euo pipefail
# This worker does not allocate resources. Submit only after separate approval.
if [[ "${1:-}" != --bounded ]]; then
  exec timeout --signal=TERM --kill-after=30s 2h bash "${BASH_SOURCE[0]}" --bounded
fi
: "${H64_EVAL_SOURCE:?}"
: "${H64_EVAL_SOURCE_CONTENT_SHA256:?}"
: "${H64_EVAL_OVERLAY:?}"
: "${H64_EVAL_EXTRA_DEPS:?}"
: "${H64_EVAL_EXTRA_RECORD_SHA256:?}"
: "${H64_EVAL_OUTPUT:?}"
: "${H64_TRAIN_OUTPUT:?}"
: "${FASTWAM_ROBOTWIN_DATA:?}"
: "${FASTWAM_ROBOTWIN_STATS:?}"
: "${FASTWAM_ROBOTWIN_INIT_CHECKPOINT:?}"
: "${DIFFSYNTH_MODEL_BASE_PATH:?}"
test ! -e "${H64_EVAL_OUTPUT}"
test -s "${H64_TRAIN_OUTPUT}/FINETUNE_STAGE_COMPLETED.json"
export H64_TRAIN_CHECKPOINT="${H64_TRAIN_OUTPUT}/train/checkpoints/weights/step_000100.pt"
test -s "${H64_TRAIN_CHECKPOINT}"
export PATH="/data/code/FastWAM/.venv/bin:${PATH}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Verified by model-free GPU diagnostic pt-0hqyfqu8. Scope to this process;
# never rewrite the shared Conda libffi symlinks or install a host driver.
test -f /lib/x86_64-linux-gnu/libffi.so.7
export LD_PRELOAD="/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
elif [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
else
  echo 'No installed NVIDIA Vulkan ICD; cannot run simulator evaluation.' >&2
  exit 1
fi
export PYTHONFAULTHANDLER=1
ulimit -c 0
export PYTHONPATH="${H64_EVAL_EXTRA_DEPS}:${H64_EVAL_OVERLAY}/rmbench_eval_deps:${H64_EVAL_OVERLAY}/curobo-v0.7.8/src:${H64_EVAL_SOURCE}/src:${H64_EVAL_SOURCE}"
export TORCH_EXTENSIONS_DIR="$(mktemp -d /tmp/fastwam-h64-eval-extensions.XXXXXX)"
export OMP_NUM_THREADS=4
export MAX_JOBS=4
cd "${H64_EVAL_SOURCE}"
python scripts/snapshot_refinement_source.py --verify "${H64_EVAL_SOURCE}"
mkdir "${H64_EVAL_OUTPUT}"
nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv | tee "${H64_EVAL_OUTPUT}/hardware.csv"
python "$(dirname "${BASH_SOURCE[0]}")/diagnose_robotwin_render.py" \
  --robotwin-root "${H64_EVAL_SOURCE}/third_party/RoboTwin" \
  --output "${H64_EVAL_OUTPUT}/render_preflight" \
  2>&1 | tee "${H64_EVAL_OUTPUT}/render_preflight_console.log"
python "$(dirname "${BASH_SOURCE[0]}")/verify_robotwin_eval_extras.py" \
  --extras "${H64_EVAL_EXTRA_DEPS}" --record-sha256 "${H64_EVAL_EXTRA_RECORD_SHA256}" \
  --robotwin-root "${H64_EVAL_SOURCE}/third_party/RoboTwin" --task click_alarmclock \
  --output "${H64_EVAL_OUTPUT}/dependency_imports.json" \
  2>&1 | tee "${H64_EVAL_OUTPUT}/dependency_imports_console.log"
python - <<'PY'
import hashlib, json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(os.environ['H64_EVAL_SOURCE']) / 'scripts'))
from verify_robotwin_h64_finetune_stage import verify

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

source = Path(os.environ['H64_EVAL_SOURCE']).resolve()
manifest = json.loads((source / 'SOURCE_MANIFEST.json').read_text())
assert manifest['content_sha256'] == os.environ['H64_EVAL_SOURCE_CONTENT_SHA256']
runtime = json.loads((source / 'ROBOTWIN_RUNTIME_MANIFEST.json').read_text())
overlay = Path(os.environ['H64_EVAL_OVERLAY']).resolve()
assert runtime['source'] == str(source) and runtime['dependency_overlay'] == str(overlay)
assert runtime['source_content_sha256'] == manifest['content_sha256']
for entry in runtime['expanded_embodiment_configs']:
    assert digest(source / entry['path']) == entry['sha256']
patch_file = overlay / 'ROBOTWIN_SETUP_PATCHES.json'
assert digest(patch_file) == runtime['dependency_patch_manifest_sha256']
for entry in json.loads(patch_file.read_text())['patches']:
    assert digest(overlay / entry['path']) == entry['after_sha256']
release = Path(os.environ['FASTWAM_ROBOTWIN_INIT_CHECKPOINT'])
assert digest(release) == '776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63'
trained = Path(os.environ['H64_TRAIN_CHECKPOINT'])
assert json.loads((Path(os.environ['H64_TRAIN_OUTPUT']) / 'FINETUNE_STAGE_COMPLETED.json').read_text())['completed'] is True
verify(os.environ['H64_TRAIN_OUTPUT'], release)
payload = torch.load(trained, map_location='meta', weights_only=True, mmap=True)
assert payload['step'] == 100 and {'mot', 'proprio_encoder'} <= payload.keys()
del payload
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
record = dict(gpu_name=torch.cuda.get_device_name(0), gpu_count=1, torch_version=torch.__version__,
              source_content_sha256=manifest['content_sha256'], checkpoint_step=100,
              h64_checkpoint_sha256=digest(trained), h32_checkpoint_sha256=digest(release),
              stats_sha256=digest(os.environ['FASTWAM_ROBOTWIN_STATS']),
              overlay=str(overlay), policy_quality_verified=False)
(Path(os.environ['H64_EVAL_OUTPUT']) / 'runtime.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
PY
python -u -m experiments.robotwin.audit_h64_prior \
  --checkpoint "${H64_TRAIN_CHECKPOINT}" --dataset "${FASTWAM_ROBOTWIN_DATA}" \
  --stats "${FASTWAM_ROBOTWIN_STATS}" --output "${H64_EVAL_OUTPUT}/prior_audit" \
  2>&1 | tee "${H64_EVAL_OUTPUT}/prior_audit_console.log"
common=(seed=42 MULTIRUN.num_gpus=1 MULTIRUN.max_tasks_per_gpu=1 \
  EVALUATION.task_name=click_alarmclock EVALUATION.eval_num_episodes=1 \
  EVALUATION.replan_steps=24 EVALUATION.num_inference_steps=10 EVALUATION.sigma_shift=5 \
  EVALUATION.horizon_audit_enabled=true EVALUATION.instruction_type=unseen \
  "EVALUATION.robotwin_root=${H64_EVAL_SOURCE}/third_party/RoboTwin" \
  "EVALUATION.dataset_stats_path=${FASTWAM_ROBOTWIN_STATS}")
python -u experiments/robotwin/run_robotwin_manager.py "${common[@]}" \
  task=robotwin_uncond_3cam_384_release_1e-4 \
  "ckpt=${FASTWAM_ROBOTWIN_INIT_CHECKPOINT}" EVALUATION.action_horizon=32 \
  "EVALUATION.output_dir=${H64_EVAL_OUTPUT}/h32" \
  2>&1 | tee "${H64_EVAL_OUTPUT}/h32_console.log"
python -u experiments/robotwin/run_robotwin_manager.py "${common[@]}" \
  task=robotwin_uncond_3cam_384_h64_1e-4 \
  "ckpt=${H64_TRAIN_CHECKPOINT}" EVALUATION.action_horizon=64 \
  "EVALUATION.output_dir=${H64_EVAL_OUTPUT}/h64" \
  2>&1 | tee "${H64_EVAL_OUTPUT}/h64_console.log"
python experiments/robotwin/compare_horizons.py \
  --h32 "${H64_EVAL_OUTPUT}/h32" --h64 "${H64_EVAL_OUTPUT}/h64" \
  --output "${H64_EVAL_OUTPUT}/matched_smoke.json" --episodes-per-task 1 --tasks click_alarmclock
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['H64_EVAL_OUTPUT'])
prior = json.loads((root / 'prior_audit/result.json').read_text())
render = json.loads((root / 'render_preflight/result.json').read_text())
assert render['passed'] is True and all(test['passed'] for test in render['tests'].values())
comparison = json.loads((root / 'matched_smoke.json').read_text())
assert prior['passed'] is True and all(prior['checks'].values())
assert comparison['summaries']['overall']['episodes'] == 2  # two conditions, each evaluated by both arms
result = dict(passed=True, full_weight_prior_audit_passed=True, paired_episode_seeds=2,
              policy_rollouts=4, task='click_alarmclock', policy_quality_verified=False,
              scope='GPU evaluation workflow preflight only; not the requested full policy-quality comparison')
with (root / 'EVAL_PREFLIGHT_PASSED.json').open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
print(json.dumps(result), flush=True)
PY
