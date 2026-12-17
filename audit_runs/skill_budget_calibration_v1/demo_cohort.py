"""Label the frozen offline demonstration cohort using only plan-time observations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from skill_labels import SKILLS, SkillTracker

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "task_terminal97_all50_20261125_v1"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    original = SOURCE / "COHORT.json"
    cohort = read(original)
    states = []
    known = {"calibration": set(), "validation": set()}
    for ep in cohort["episodes"]:
        task, index, split = ep["task"], ep["episode_index"], ep["split"]
        target = set(ep["frames"])
        assert len(target) == 3 and all(frame % 8 == 0 for frame in target)
        assert index not in known[split]
        known[split].add(index)
        path = Path(ep["parquet_path"])
        trajectory = pq.read_table(path, columns=["frame_index", "episode_index", "observation.state"])
        assert len(trajectory) == ep["length"] and set(trajectory["episode_index"].to_pylist()) == {index}
        assert trajectory["frame_index"].to_pylist() == list(range(len(trajectory)))
        raw = np.asarray(trajectory["observation.state"].to_pylist())
        assert raw.shape == (ep["length"], 14) and np.isfinite(raw).all()
        tracker = SkillTracker(task)
        for frame in range(0, max(target) + 1, 8):
            skill = tracker.observe(raw[frame])
            if frame in target:
                states.append(dict(task=task, split=split, episode_index=index, frame_index=frame,
                                   skill=skill, openings=raw[frame, [6, 13]].tolist(),
                                   closed=list(tracker.closed)))
    assert not known["calibration"] & known["validation"]
    assert len(states) == 2100 and len({(r["episode_index"], r["frame_index"]) for r in states}) == 2100
    coverage = {}
    for split, count in (("calibration", 1200), ("validation", 900)):
        rows = [r for r in states if r["split"] == split]
        assert len(rows) == count and len({r["task"] for r in rows}) == 50
        coverage[split] = {}
        for skill in SKILLS:
            selected = [r for r in rows if r["skill"] == skill]
            coverage[split][skill] = dict(states=len(selected), episodes=len({r["episode_index"] for r in selected}),
                                          tasks=len({r["task"] for r in selected}))
    write(ROOT / "DEMO_COHORT.json", dict(source_sha256=sha(original),
          labeler_sha256=sha(ROOT / "skill_labels.py"), coverage=coverage, states=states))
    print(json.dumps(coverage), flush=True)


if __name__ == "__main__":
    prepare()
