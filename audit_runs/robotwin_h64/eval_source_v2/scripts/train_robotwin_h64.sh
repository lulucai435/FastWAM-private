#!/usr/bin/env bash
set -euo pipefail

# Run from a frozen source checkout with the FastWAM environment activated.
NPROC="${1:?Usage: bash scripts/train_robotwin_h64.sh NPROC OUTPUT [hydra overrides...]}"
OUTPUT="${2:?Missing output directory}"
shift 2
MICROBATCH="${H64_MICROBATCH:-16}"
if [[ "${NNODES:-1}" != 1 ]]; then
  echo "This launcher supports one worker only; multi-node topology is not validated." >&2
  exit 2
fi
if ! [[ "${NPROC}" =~ ^[1-9][0-9]*$ && "${MICROBATCH}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC and H64_MICROBATCH must be positive integers." >&2
  exit 2
fi
if (( 1024 % (NPROC * MICROBATCH) != 0 )); then
  echo "NPROC * H64_MICROBATCH must divide the released effective batch 1024." >&2
  exit 2
fi
for arg in "$@"; do
  case "${arg}" in
    batch_size=*|+batch_size=*|++batch_size=*|gradient_accumulation_steps=*|+gradient_accumulation_steps=*|++gradient_accumulation_steps=*)
      echo "Use H64_MICROBATCH to preserve effective batch 1024." >&2
      exit 2
      ;;
  esac
done
ACCUMULATION=$((1024 / (NPROC * MICROBATCH)))
: "${FASTWAM_ROBOTWIN_DATA:?Set the extracted robotwin2.0 directory}"
: "${FASTWAM_ROBOTWIN_STATS:?Set the released RoboTwin normalization JSON}"
: "${FASTWAM_ACTION_BACKBONE:?Set the released linear-interpolated ActionDiT bootstrap}"
: "${FASTWAM_TEXT_CACHE:?Set the precomputed RoboTwin text cache directory}"
: "${DIFFSYNTH_MODEL_BASE_PATH:?Set the Wan model cache directory}"

test -f "${FASTWAM_ROBOTWIN_DATA}/meta/info.json"
test -f "${FASTWAM_ROBOTWIN_STATS}"
test -f "${FASTWAM_ACTION_BACKBONE}"
test -d "${FASTWAM_TEXT_CACHE}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'

exec bash scripts/train_zero2.sh "${NPROC}" \
  task=robotwin_uncond_3cam_384_h64_1e-4 \
  "output_dir=${OUTPUT}" \
  "data.train.dataset_dirs=[${FASTWAM_ROBOTWIN_DATA}]" \
  "data.val.dataset_dirs=[${FASTWAM_ROBOTWIN_DATA}]" \
  "data.train.pretrained_norm_stats=${FASTWAM_ROBOTWIN_STATS}" \
  "data.val.pretrained_norm_stats=${FASTWAM_ROBOTWIN_STATS}" \
  "data.train.text_embedding_cache_dir=${FASTWAM_TEXT_CACHE}" \
  "data.val.text_embedding_cache_dir=${FASTWAM_TEXT_CACHE}" \
  "model.action_dit_pretrained_path=${FASTWAM_ACTION_BACKBONE}" \
  "batch_size=${MICROBATCH}" \
  "gradient_accumulation_steps=${ACCUMULATION}" \
  "$@"
