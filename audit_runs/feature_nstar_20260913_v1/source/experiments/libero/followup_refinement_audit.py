"""Finite multi-task rollout collection and matched-interval prior ablation.

Only the normal full-NFE prediction controls the environment. Ablations replay
saved observations after collection; they never step or reset the simulator.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from adaptive_refinement_audit import build_zero_filled_action_prior

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
PRIOR_KINDS = ("true", "shuffled", "zero")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def array(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def array_hash(value) -> str:
    value = np.ascontiguousarray(array(value))
    return hashlib.sha256(str(value.shape).encode() + value.tobytes()).hexdigest()


def rmse(left, right) -> float:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return float(np.sqrt(np.mean(difference ** 2)))


def load_episodes(roots: list[Path]) -> list[dict]:
    episodes, seen = [], set()
    for root in roots:
        for path in sorted((root / "adaptive_refinement_audit/episodes").glob("*.json")):
            episode = json.loads(path.read_text())
            identity = (episode["suite_name"], episode["task_id"], episode["episode_id"])
            if identity in seen:
                raise ValueError(f"Duplicate episode {identity}")
            seen.add(identity)
            episode["source_file"] = str(path.resolve())
            episodes.append(episode)
    if not episodes:
        raise ValueError("No episodes found")
    return episodes


def matched_states(episodes: list[dict]) -> list[dict]:
    states = []
    for episode in episodes:
        for index, current in enumerate(episode["replans"]):
            if index == 0 or not current.get("oracle"):
                continue
            previous = episode["replans"][index - 1]
            prior, overlap = build_zero_filled_action_prior(
                previous["baseline"]["normalized_action"],
                previous["num_actions_executed"], episode["action_horizon"],
            )
            if overlap == 0:
                continue
            identity = (
                f"{episode['suite_name']}_task{episode['task_id']:02d}"
                f"_episode{episode['episode_id']:03d}_chunk{index:04d}"
            )
            states.append(dict(
                state_id=identity, episode=episode, current=current,
                previous=previous, prior=prior, overlap=overlap,
            ))
    return sorted(states, key=lambda state: state["state_id"])


def shuffled_donors(states: list[dict], seed: int = 42) -> dict[str, dict]:
    """One-to-one permutation preserving the entire within-task prior marginal.

    A donor must have the same overlap, a different episode AND a different
    control-chunk index. Bipartite matching enforces these constraints without
    selecting donor content based on any error or model output.
    """
    groups = defaultdict(list)
    for state in states:
        ep = state["episode"]
        groups[(ep["suite_name"], ep["task_id"], state["overlap"])].append(state)
    donors = {}
    for group_key, group in sorted(groups.items()):
        group_seed = int.from_bytes(hashlib.sha256(f"{seed}:{group_key}".encode()).digest()[:8], "big")
        rng = np.random.default_rng(group_seed)
        candidates = {}
        for i, focal in enumerate(group):
            valid = [j for j, donor in enumerate(group)
                     if donor["episode"]["episode_id"] != focal["episode"]["episode_id"]
                     and donor["current"]["control_chunk_index"] != focal["current"]["control_chunk_index"]]
            candidates[i] = list(rng.permutation(valid))
        assigned = {}

        def augment(i, visited):
            for j in candidates[i]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in assigned or augment(assigned[j], visited):
                    assigned[j] = i
                    return True
            return False

        for i in rng.permutation(len(group)):
            if not augment(i, set()):
                raise ValueError(f"Cannot construct constrained donor permutation for {group_key}")
        for j, i in assigned.items():
            donors[group[i]["state_id"]] = group[j]
    return donors


def serialize_prediction(prediction: dict) -> dict:
    result = {"normalized_action": array(prediction["action"]).tolist()}
    result["sampling"] = {
        key: array(value).tolist() if isinstance(value, (torch.Tensor, np.ndarray)) else value
        for key, value in prediction["sampling"].items()
    }
    return result


def validate_matched_predictions(records: dict, priors: dict, noise, nfe: int) -> None:
    schedule = None
    for kind in PRIOR_KINDS:
        record = records[kind]
        sampling = record["sampling"]
        if sampling["requested_nfe"] != nfe or sampling["actual_nfe"] != nfe:
            raise AssertionError("NFE mismatch")
        if sampling["start_sigma"] != 0.75:
            raise AssertionError("Integration interval mismatch")
        np.testing.assert_array_equal(array(sampling["initial_noise"]).reshape(-1), array(noise).reshape(-1))
        expected = 0.25 * array(priors[kind]) + 0.75 * array(noise).reshape(array(priors[kind]).shape)
        np.testing.assert_array_equal(array(sampling["initial_flow_state"]).reshape(-1), expected.reshape(-1))
        current = (sampling["timesteps"], sampling["deltas"])
        if schedule is not None and current != schedule:
            raise AssertionError("Timestep/delta mismatch")
        schedule = current
        if not np.isfinite(array(record["normalized_action"])).all():
            raise AssertionError("Non-finite action")


def replay_state(state: dict, donor: dict, cfg, model, processor, output: Path) -> dict:
    from eval_libero_single import _images_to_model_input, DEFAULT_PROMPT

    episode, current = state["episode"], state["current"]
    obs_path = (Path(episode["source_file"]).parent / current["observation_file"]).resolve()
    with np.load(obs_path, allow_pickle=False) as observation:
        images = {key.removeprefix("image_"): observation[key].copy()
                  for key in observation.files if key.startswith("image_")}
        proprio = torch.from_numpy(observation["normalized_proprio"].copy())
    height, width = map(int, cfg.data.train.video_size)
    image = _images_to_model_input(images, cfg, processor, width, height, "cuda", model.torch_dtype)
    noise = torch.as_tensor(current["baseline"]["initial_noise"], dtype=torch.float32)
    kwargs = dict(
        prompt=DEFAULT_PROMPT.format(task=episode["task_description"]), input_image=image,
        action_horizon=episode["action_horizon"], proprio=proprio,
        negative_prompt="", text_cfg_scale=1.0, sigma_shift=5.0,
        initial_noise=noise, seed=None, rand_device="cpu", tiled=False,
        compile_action_infer=True, return_sampling_metadata=True,
    )
    immutable_hashes = dict(image=array_hash(image), proprio=array_hash(proprio), noise=array_hash(noise))
    reference = serialize_prediction(model.infer_action(**kwargs, num_inference_steps=10))
    reference_action = array(reference["normalized_action"])
    drift = rmse(reference_action, current["baseline"]["normalized_action"])
    # Independent fresh reference is always used. A large mismatch means the
    # replay contract is wrong; never silently compare differing observations.
    if drift > 0.001:
        raise AssertionError(f"Saved-observation full-NFE replay drift {drift:.8g}: {state['state_id']}")
    priors = dict(true=state["prior"], shuffled=donor["prior"], zero=torch.zeros_like(state["prior"]))
    predictions, metrics = {}, []
    overlap = state["overlap"]
    for nfe in (2, 4):
        cold = serialize_prediction(model.infer_action(**kwargs, num_inference_steps=nfe))
        matched = {}
        # Counterbalance call order per state, while preserving paired inputs.
        kinds = list(PRIOR_KINDS)
        rotation = int.from_bytes(hashlib.sha256(state["state_id"].encode()).digest()[:2], "big") % 3
        for kind in kinds[rotation:] + kinds[:rotation]:
            matched[kind] = serialize_prediction(model.infer_action(
                **kwargs, num_inference_steps=nfe, action_prior=priors[kind], start_sigma=0.75,
            ))
        validate_matched_predictions(matched, priors, noise, nfe)
        predictions[str(nfe)] = dict(cold=cold, **matched)
        for kind, prediction in predictions[str(nfe)].items():
            action = array(prediction["normalized_action"])
            metrics.append(dict(
                kind=kind, nfe=nfe,
                overlap_rmse=rmse(action[:overlap], reference_action[:overlap]),
                full_rmse=rmse(action, reference_action),
                arm_overlap_rmse=rmse(action[:overlap, :-1], reference_action[:overlap, :-1]),
                gripper_overlap_mae=float(np.mean(np.abs(action[:overlap, -1] - reference_action[:overlap, -1]))),
            ))
    assert immutable_hashes == dict(image=array_hash(image), proprio=array_hash(proprio), noise=array_hash(noise))
    payload = dict(
        schema_version=1, state_id=state["state_id"], suite_name=episode["suite_name"],
        task_id=episode["task_id"], episode_id=episode["episode_id"],
        episode_success=episode["success"], control_chunk_index=current["control_chunk_index"],
        env_step=current["env_step"], overlap=overlap, source_episode=episode["source_file"],
        observation_file=str(obs_path), observation_file_sha256=hashlib.sha256(obs_path.read_bytes()).hexdigest(),
        input_hashes=immutable_hashes, source_commit=os.environ.get("FASTWAM_SOURCE_COMMIT", "unknown"),
        donor_state_id=donor["state_id"], donor_episode=donor["episode"]["source_file"],
        donor_control_chunk_index=donor["current"]["control_chunk_index"],
        donor_previous_executed_actions=donor["previous"]["num_actions_executed"],
        previous_executed_actions=state["previous"]["num_actions_executed"],
        priors={key: array(value).tolist() for key, value in priors.items()},
        reference=reference, saved_reference_rmse=drift, predictions=predictions, metrics=metrics,
        prior_staleness_overlap_rmse=rmse(array(priors["true"])[:overlap], reference_action[:overlap]),
        prior_staleness_prefix4_rmse=rmse(array(priors["true"])[:4], reference_action[:4]),
        matched_invariants_validated=True,
    )
    write_json(output / "states" / f"{state['state_id']}.json", payload)
    return payload


def load_runtime(output: Path):
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from eval_libero_single import (
        _load_model_checkpoint, _resolve_dataset_stats_path,
        load_dataset_stats_from_json, set_global_seed,
    )

    root = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = hydra.compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4",
            "ckpt=/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224.pt",
            "EVALUATION.dataset_stats_path=/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json",
            "EVALUATION.sigma_shift=5.0", "EVALUATION.num_trials=3",
            "EVALUATION.compile_action_infer=true", f"EVALUATION.output_dir={output}",
            "AUDIT.enabled=true", "AUDIT.max_oracle_replans_per_episode=8",
            "AUDIT.warm_nfe=[2,4]", "AUDIT.warm_sigmas=[0.75,1.0]",
            "+AUDIT.target_successful_episodes=3", "+AUDIT.max_episode_attempts=6",
        ])
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "followup_config.yaml", resolve=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(_resolve_dataset_stats_path(cfg))))
    write_json(output / "runtime.json", dict(
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        source_root=str(root), source_commit=os.environ.get("FASTWAM_SOURCE_COMMIT"),
        checkpoint=cfg.ckpt, pid=os.getpid(), started_at=time.time(),
    ))
    return cfg, model, processor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg, model, processor = load_runtime(args.output / "expansion")
    pilot_episodes = load_episodes([args.pilot])
    pilot_states = matched_states(pilot_episodes)
    pilot_donors = shuffled_donors(pilot_states)
    with torch.no_grad():
        # Two independent original suites test replay before any new rollout.
        checks = [next(s for s in pilot_states if s["episode"]["suite_name"] == suite)
                  for suite in ("libero_spatial", "libero_10")]
        for state in checks:
            result = replay_state(state, pilot_donors[state["state_id"]], cfg, model, processor, args.output / "preflight")
            print(f"PREFLIGHT {state['state_id']} replay_rmse={result['saved_reference_rmse']:.9g}", flush=True)
        write_json(args.output / "preflight/PASSED.json", dict(states=[s["state_id"] for s in checks]))
        if args.preflight_only:
            return
        from eval_libero_single import _run_task_to_file, _result_file
        task_results = []
        for suite in SUITES:
            for task_id in (1, 2):
                existing = _result_file(args.output / "expansion", suite, task_id)
                if existing:
                    result = json.loads(existing.read_text())
                else:
                    _, result = _run_task_to_file(
                        cfg=cfg, suite_name=suite, task_id=task_id, model=model, processor=processor,
                        action_horizon=int(cfg.data.train.num_frames) - 1,
                        input_h=int(cfg.data.train.video_size[0]), input_w=int(cfg.data.train.video_size[1]),
                        model_device="cuda", output_root=args.output / "expansion", worker_id="followup",
                    )
                task_results.append(result)
                print(f"COLLECTED {suite}/task{task_id}: {result['successes']}/{result['total_episodes']}", flush=True)
        episodes = load_episodes([args.pilot, args.output / "expansion"])
        states = matched_states(episodes)
        donors = shuffled_donors(states)
        write_json(args.output / "matched/donor_manifest.json", dict(
            seed=42, rule="within-task one-to-one permutation; different episode and chunk; same overlap",
            states={s["state_id"]: donors[s["state_id"]]["state_id"] for s in states},
        ))
        for index, state in enumerate(states):
            target = args.output / "matched/states" / f"{state['state_id']}.json"
            if target.exists():
                previous = json.loads(target.read_text())
                assert previous["donor_state_id"] == donors[state["state_id"]]["state_id"]
                assert previous["matched_invariants_validated"]
                continue
            result = replay_state(state, donors[state["state_id"]], cfg, model, processor, args.output / "matched")
            print(f"MATCHED {index + 1}/{len(states)} {state['state_id']} replay_rmse={result['saved_reference_rmse']:.8g}", flush=True)
    write_json(args.output / "RAW_COMPLETE.json", dict(
        episodes=len(episodes), states=len(states), tasks=12,
        source_roots=[str(args.pilot), str(args.output / "expansion")],
        task_results=task_results, completed_at=time.time(),
        all_new_tasks_have_three_successes=all(r["successes"] >= 3 for r in task_results),
    ))


if __name__ == "__main__":
    main()
