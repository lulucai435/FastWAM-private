"""Read-only snapshot/input verification before the bounded GPU audit."""
import argparse
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
SOURCE = RUN / "source_v1"
EXPECTED_SOURCE = "ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((SOURCE / "SOURCE_MANIFEST.json").read_text())
    actual = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    assert manifest["content_sha256"] == actual == EXPECTED_SOURCE
    for entry in manifest["files"]:
        assert sha(SOURCE / entry["path"]) == entry["sha256"], entry["path"]
    inputs = json.loads((RUN / "INPUTS.json").read_text())
    replay = Path(inputs["replay_manifest"])
    assert sha(replay) == inputs["replay_sha256"]
    states = json.loads(replay.read_text())["states"]
    episodes = json.loads((replay.parent / "BASELINE_INPUTS.json").read_text())["episodes"]
    for state in inputs["states"]:
        assert sha(replay.parent / state["observation_file"]) == state["observation_sha256"]
        metadata = next(s for s in states if s["key"] == state["key"])
        episode = next(e for e in episodes if [e["suite"], e["task"], e["episode"]] == state["key"][:3])
        assert sha(Path(episode["source_path"])) == metadata["source_episode_sha256"]
    assert not Path("/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1").exists()
    if not args.cpu_only:
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        print("CUDA PREFLIGHT", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
    print(f"PREFLIGHT PASS: {len(manifest['files'])} source files, 4 frozen states, exact /share provenance.", flush=True)


if __name__ == "__main__":
    main()
