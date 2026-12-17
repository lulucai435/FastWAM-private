#!/usr/bin/env bash
set -euo pipefail
AB_BOOT_ROOT=/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2
AB_BOOT_DIR="$AB_BOOT_ROOT/attempts/robotwin_pipeline_v2_a5_pool02/bootstrap"
AB_FFMPEG=/data/code/FastWAM/.venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
mkdir -p "$AB_BOOT_DIR/bin"
exec > "$AB_BOOT_DIR/bootstrap.log" 2>&1
test -x "$AB_FFMPEG"
if [[ -L "$AB_BOOT_DIR/bin/ffmpeg" ]]; then
  test "$(readlink "$AB_BOOT_DIR/bin/ffmpeg")" = "$AB_FFMPEG"
else
  ln -s "$AB_FFMPEG" "$AB_BOOT_DIR/bin/ffmpeg"
fi
export PATH="$AB_BOOT_DIR/bin:$PATH"
ffmpeg -version
export AB_FFMPEG AB_BOOT_DIR
/data/code/FastWAM/.venv/bin/python - <<'PY'
import hashlib,json,os
from pathlib import Path
p=Path(os.environ['AB_FFMPEG'])
record={'executable':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
        'change':'Expose existing imageio bundled ffmpeg as the native evaluator ffmpeg command',
        'runtime_code_sha':'64ce3241520a0b9a308bc6007757a6f5bc1504bbe26b5fa8ed9d05989c83b016'}
(Path(os.environ['AB_BOOT_DIR'])/'DEPENDENCY_MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n')
PY
exec bash "$AB_BOOT_ROOT/run_worker.sh" robotwin pipeline robotwin_pipeline_v2_a5_pool02
