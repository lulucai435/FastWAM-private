"""Resolve immutable native/pilot receipts without rewriting source records."""
from functools import lru_cache
from pathlib import Path

from common import ROOT, read, sha

PILOT = ROOT.parent / "bac_transfer_verification_20261129_v1/closed_loop"


@lru_cache(None)
def reused():
    return read(ROOT / "PILOT_REUSE.json")


def locate(task, index, native):
    info = reused().get(f"{task}/{index}")
    if info is None:
        return native, ROOT / "MANIFEST.json", index
    assert not native.exists(), (task, index, "duplicate rollout")
    path = PILOT / "runs" / task / "search/episodes" / f"{2*index:04d}.json"
    assert path == Path(info["path"]) and sha(path) == info["sha256"]
    return path, PILOT / "MANIFEST.json", 2*index
