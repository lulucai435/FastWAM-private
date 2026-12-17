"""Shared, non-secret experiment paths and immutable manifest helpers."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
VIDEO = ROOT.parent / 'video_refresh_20261021_v1'
JOINT = ROOT.parent / 'fastwam_joint_budget_20261024_v1'
CAL = BASE / 'attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c'
BUDGETS = (0, 25, 50, 75)


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify():
    manifest = read(ROOT / 'MANIFEST.json')
    for name, expected in manifest['files'].items():
        assert sha(name) == expected, 'Pinned file changed: ' + name
    return manifest
