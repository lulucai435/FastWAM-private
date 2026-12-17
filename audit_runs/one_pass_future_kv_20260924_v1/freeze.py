"""Build a new source snapshot, without modifying any historical snapshot."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
DEST = RUN / "source_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError("Never overwrite an existing snapshot; use a new version")
    DEST.mkdir()
    files = []
    for directory, suffixes in [("src", {".py"}), ("configs", {".yaml", ".yml", ".json"}),
                                ("experiments/libero", {".py"}), ("tests", {".py"})]:
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts:
                relative = path.relative_to(ROOT)
                target = DEST / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                files.append({"path": str(relative), "sha256": sha(target)})
    source_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    payload = {"files": files, "content_sha256": source_digest}
    (DEST / "SOURCE_MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n")
    shared = ROOT / "audit_runs/previous_action_refinement_20260922_v1/frozen_v1"
    manifest = shared / "BASELINE_REPLAY_INPUTS.json"
    expected = "1204963f494864a1b50cacea65d2ce0145de56e3d9a9e1245d6e568d9e433b6b"
    assert sha(manifest) == expected
    states = [s for s in json.loads(manifest.read_text())["states"] if s["key"][1:] == [0, 0, 0]]
    assert len(states) == 4 and len({s["key"][0] for s in states}) == 4
    for state in states:
        assert sha(shared / state["observation_file"]) == state["observation_sha256"]
    inputs = {"replay_manifest": str(manifest), "replay_sha256": expected,
              "states": [{k: s[k] for k in ("key", "observation_file", "observation_sha256", "instruction")}
                         for s in states]}
    (RUN / "INPUTS.json").write_text(json.dumps(inputs, indent=2) + "\n")
    print(json.dumps({"source_files": len(files), "source_sha256": source_digest,
                      "states": [s["key"] for s in states]}))


if __name__ == "__main__":
    main()
