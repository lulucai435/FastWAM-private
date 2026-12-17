"""Stage or verify one immutable Experiment-A control state for the GPU smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from audit_future_prior_inputs import check_observation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(episode_path: Path, index: int, output: Path) -> dict:
    episode = json.loads(episode_path.read_text())
    if index < 0 or index >= len(episode["replans"]):
        raise ValueError("Requested replan index is out of range")
    if (episode["action_horizon"], episode["action_dim"], episode["configured_replan_steps"]) != (32, 7, 10):
        raise ValueError("Expected the original H=32, D=7, E=10 policy")
    replan = episode["replans"][index]
    baseline = replan["baseline"]
    if baseline["actual_nfe"] != 10 or baseline["start_sigma"] != 1:
        raise ValueError("Expected the original full, cold-start action sampler")
    for key in ("normalized_action", "initial_noise"):
        values = np.asarray(baseline[key])
        if values.shape != (32, 7) or not np.isfinite(values).all():
            raise ValueError(f"Invalid baseline {key}")
    observation = (episode_path.parent / replan["observation_file"]).resolve()
    check_observation(observation)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(observation, output / "observation.npz")
    state = {key: episode[key] for key in (
        "suite_name", "task_id", "episode_id", "task_description", "action_horizon", "action_dim",
        "configured_replan_steps", "seed")}
    state.update(control_chunk_index=replan["control_chunk_index"], env_step=replan["env_step"],
                 observation_file="observation.npz", observation_sha256=sha(observation),
                 baseline={key: baseline[key] for key in (
                     "normalized_action", "initial_noise", "actual_nfe", "start_sigma", "timesteps", "deltas")},
                 original_episode_file=str(episode_path.resolve()), original_episode_sha256=sha(episode_path))
    (output / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    manifest = {name: sha(output / name) for name in ("state.json", "observation.npz")}
    (output / "INPUT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(root: Path) -> dict:
    manifest = json.loads((root / "INPUT_MANIFEST.json").read_text())
    if set(manifest) != {"state.json", "observation.npz"}:
        raise ValueError("Unexpected input manifest files")
    for name, expected in manifest.items():
        if sha(root / name) != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.episode or args.output:
            parser.error("--verify cannot be combined with staging options")
        result = verify(args.verify)
    else:
        if not args.episode or not args.output:
            parser.error("Staging requires --episode and --output")
        result = stage(args.episode, args.index, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
