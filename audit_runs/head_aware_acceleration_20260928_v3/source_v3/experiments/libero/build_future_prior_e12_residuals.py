"""C0: verify E12 plans, decode causal RGB prefixes, and extract frozen features."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.libero.audit_future_prior_inputs import tail_errors
from experiments.libero.build_future_prior_residuals import read_verified_plan, residual_metrics, VAE_SHA256
from experiments.libero.future_prior_collection import CAMERAS, file_sha256, write_json, validate_collection_config
from experiments.libero.future_prior_e12 import (
    REPRESENTATIONS, SIGNALS, decode_prefix, frozen_frame_features, realized_rgb,
    temporal_distances, verify_decoder_indexing,
)


def collect_residuals(collection, output, *, vae, cfg, expected_episodes, device="cuda", dtype=torch.bfloat16):
    validate_collection_config(cfg, 32)
    if int(cfg.EVALUATION.replan_steps) != 12 or cfg.FUTURE_PRIOR.protocol != "e12_partial_rgb":
        raise ValueError("C0 requires explicit E12 partial-RGB configuration")
    episodes, seen = [], set()
    for path in sorted((collection / "future_prior_e12").glob("*/task*/episode*/episode.json")):
        episode = json.loads(path.read_text())
        key = (episode["suite"], episode["task"], episode["episode"])
        if key in seen:
            raise ValueError("Duplicate episode")
        seen.add(key)
        if not episode["complete"] or episode["schema"] != "future-prior-e12-v1":
            raise ValueError("Incomplete/non-E12 episode")
        if tuple(episode[k] for k in ("H", "E", "K", "full_overlap", "action_nfe", "seed")) != (32, 12, 4, 20, 10, 42):
            raise ValueError("Wrong fixed E12 policy")
        if episode["frame_offsets"] != [0, 4, 8, 12] or episode["probe_seeds"] != [0, 1, 2, 3]:
            raise ValueError("Wrong E12 frame cadence/seeds")
        if not episode["instruction"] or not episode["initial_state"] or not episode["plans"]:
            raise ValueError("Missing conditioning/plans")
        if episode["transitions"] != len(episode["plans"]) - 1:
            raise ValueError("Wrong episode transition count")
        if not isinstance(episode["success"], bool) or episode["termination_reason"] not in ("success", "max_steps"):
            raise ValueError("Invalid episode termination")
        if episode["success"] != (episode["termination_reason"] == "success"):
            raise ValueError("Success/termination mismatch")
        episodes.append((path, episode))
    if not seen or seen != expected_episodes:
        raise ValueError(f"Fixed episode coverage mismatch: missing={expected_episodes-seen}, extra={seen-expected_episodes}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "representations").mkdir()
    sources, rows, transitions, inventory = {}, [], [], []
    indexing = None
    for path, episode in episodes:
        sources[str(path.resolve())] = file_sha256(path)
        inventory.append({k: episode[k] for k in ("suite", "task", "episode", "initial_state", "instruction", "success", "termination_reason", "transitions")})
        inventory[-1]["plans"] = len(episode["plans"])
        previous = previous_record = None
        executed_count = 0
        for index, plan in enumerate(episode["plans"]):
            if (plan["index"] != index or plan["has_next_replan"] != (index < len(episode["plans"]) - 1)
                    or plan["action_nfe"] != 10 or plan["start_sigma"] != 1.0):
                raise ValueError("Wrong plan sequence/protocol")
            current = read_verified_plan(path.parent, plan, execution_steps=12)
            sources[str((path.parent / plan["file"]).resolve())] = plan["sha256"]
            executed_count += plan["num_actions_executed"]
            if previous is not None:
                if previous_record["num_actions_executed"] != 12 or plan["env_step"] - previous_record["env_step"] != 12:
                    raise ValueError("Not an exact E12 transition")
                if any(not np.array_equal(previous[f"frames_{cam}"][-1], current[f"frames_{cam}"][0]) for cam in CAMERAS):
                    raise ValueError("Realized endpoint differs from next planning observation")
                if indexing is None:
                    indexing = verify_decoder_indexing(vae, previous["observation_latent"], previous["prediction_seed0"],
                                                        device=device, dtype=dtype)
                    write_json(output / "DECODER_INDEXING.json", indexing)
                rgb = realized_rgb({cam: previous[f"frames_{cam}"] for cam in CAMERAS})
                features = frozen_frame_features(vae, rgb, device=device, dtype=dtype)
                predicted_rgb = np.stack([decode_prefix(vae, previous["observation_latent"], previous[f"prediction_seed{seed}"],
                                                         device=device, dtype=dtype) for seed in range(4)])
                predicted_features = np.stack([frozen_frame_features(vae, p, device=device, dtype=dtype) for p in predicted_rgb])
                representations = {
                    "rgb_predictions": predicted_rgb, "rgb_realized": rgb[1:], "rgb_initial": rgb[0],
                    "vae_predictions": predicted_features, "vae_realized": features[1:], "vae_initial": features[0],
                }
                k4, full = tail_errors(previous["normalized_action"], current["normalized_action"], 12)
                base = {k: episode[k] for k in ("suite", "task", "episode")}
                base.update(transition_idx=index, previous_env_step=previous_record["env_step"], current_env_step=plan["env_step"],
                            episode_success=episode["success"], action_tail_rmse_K4=k4, action_tail_rmse_full20=full,
                            reliable_lt_0p1=int(k4 < 0.1))
                cached = residual_metrics(previous["observation_latent"], current["observation_latent"])
                base.update({key.replace("R_", "cached_drift_"): value for key, value in cached.items()})
                for rep in REPRESENTATIONS:
                    drift = temporal_distances(np.broadcast_to(representations[f"{rep}_initial"], representations[f"{rep}_realized"].shape),
                                               representations[f"{rep}_realized"])
                    base.update({f"{rep}_drift_{name}": float(value) for name, value in zip(SIGNALS, drift)})
                for seed in range(4):
                    row = {**base, "probe_seed": seed}
                    for rep in REPRESENTATIONS:
                        values = temporal_distances(representations[f"{rep}_predictions"][seed], representations[f"{rep}_realized"])
                        row.update({f"{rep}_{name}": float(value) for name, value in zip(SIGNALS, values)})
                    rows.append(row)
                artifact = output / "representations" / f"transition{len(transitions):05d}.npz"
                with artifact.open("xb") as stream:
                    np.savez_compressed(stream, **representations)
                transitions.append({**base, "file": str(artifact.relative_to(output)), "sha256": file_sha256(artifact),
                                    "previous_plan": str((path.parent / previous_record["file"]).resolve()),
                                    "current_plan": str((path.parent / plan["file"]).resolve())})
                print(f"E12_RESIDUAL_TRANSITION {len(transitions)} {episode['suite']}/task{episode['task']}/ep{episode['episode']}/{index}", flush=True)
            previous, previous_record = current, plan
        inventory[-1]["executed_actions"] = executed_count
    if not transitions or indexing is None:
        raise ValueError("No completed E12 transition; cannot claim residual audit completion")
    with (output / "transitions_by_seed.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plans = sum(row["plans"] for row in inventory)
    summary = {"schema": "future-prior-residuals-e12-v1", "E": 12, "M": 4, "episodes": len(inventory),
               "successes": sum(row["success"] for row in inventory), "episode_inventory": inventory,
               "transitions": len(transitions), "rows": len(rows), "plans": plans,
               "normal_action_dit_nfe": plans * 10, "extra_video_dit_nfe": plans * 4,
               "extra_action_dit_nfe": 0, "extra_observation_prefills": 0, "extra_text_embeddings": 0,
               "vae_prediction_decode_calls": 4 * len(transitions), "vae_indexing_decode_calls": 4,
               "vae_single_frame_feature_encode_calls": 16 * len(transitions),
               "censored_terminal_plans": len(inventory), "realized_offsets": [0, 4, 8, 12],
               "no_realized_plus16": True, "no_complete_future_gt_latent": True, "no_adaptive_intervention": True,
               "feature_representation": "frozen released policy VAE scaled mean, independent one-frame encode of identical aligned float RGB [-1,1]",
               "rgb_preprocessing": "float [0,1]; bilinear antialiased 224x224/camera, horizontal; decoder clamp; no predicted uint8 quantization",
               "sources": sources, "transition_files": transitions,
               "decoder_indexing_sha256": file_sha256(output / "DECODER_INDEXING.json"),
               "table_sha256": file_sha256(output / "transitions_by_seed.csv")}
    write_json(output / "RESIDUALS_COMPLETE.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("collection", "config", "vae", "tasks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, required=True, choices=(1, 3))
    args = parser.parse_args()
    if not torch.cuda.is_available() or file_sha256(args.vae) != VAE_SHA256:
        raise ValueError("Requires authorized GPU worker and exact released VAE")
    from omegaconf import OmegaConf
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    cfg = OmegaConf.load(args.config)
    tasks = [line.strip().split(",") for line in args.tasks.read_text().splitlines() if line.strip()]
    if len({(suite, int(task)) for suite, task in tasks}) != len(tasks):
        raise ValueError("Duplicate task")
    expected = {(suite, int(task), ep) for suite, task in tasks for ep in range(args.episodes_per_task)}
    vae = _load_registered_model(str(args.vae), "wan_video_vae", torch_dtype=torch.bfloat16, device="cuda").eval()
    vae.requires_grad_(False)
    summary = collect_residuals(args.collection, args.output, vae=vae, cfg=cfg, expected_episodes=expected)
    summary.update(vae_sha256=file_sha256(args.vae), config_sha256=file_sha256(args.config),
                   tasks_sha256=file_sha256(args.tasks), episodes_per_task=args.episodes_per_task)
    write_json(args.output / "RESIDUALS_COMPLETE.json", summary)
    print(json.dumps({k: summary[k] for k in ("episodes", "successes", "transitions", "rows")}), flush=True)


if __name__ == "__main__":
    main()
