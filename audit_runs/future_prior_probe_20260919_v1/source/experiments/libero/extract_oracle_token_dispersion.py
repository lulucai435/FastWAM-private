"""Extract only the first sigma=1 forward on all 550 delta=.01 oracle states.

Never resets/steps an environment, never reruns the proper-N sweep. N=1 is
used solely to terminate infer_action after the shared first forward; its final
action is discarded. Original oracle labels are independently checked from
saved raw action chunks, not recomputed with the GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_token_dispersion import SUITES, write_csv
from oracle_dynamic_n_audit import array_hash


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    paths = sorted((root / "oracle_dynamic_n_audit/oracle/episodes").glob("*.json"))
    expected = {(s, t, e) for s in SUITES for t in range(3) for e in range(3)}
    seen, states = set(), []
    for path in paths:
        ep = json.loads(path.read_text())
        key = (ep["suite_name"], ep["task_id"], ep["episode_id"])
        if key in seen or ep["oracle_delta"] != .01 or ep["mode"] != "oracle":
            raise ValueError("Duplicated/non-primary oracle episode")
        seen.add(key)
        episode_hash = file_hash(path)
        for r in ep["replans"]:
            candidates = r["sweep"]["candidates"]
            assert [c["nfe"] for c in candidates] == list(range(1, 11))
            reference = np.asarray(r["reference"]["normalized_action"], np.float64)
            errors = [float(np.sqrt(np.mean((np.asarray(c["normalized_action"], np.float64) - reference) ** 2)))
                      for c in candidates]
            nstar = next(n for n, error in enumerate(errors, 1) if error < .01)
            assert nstar == r["selected_n"] == r["sweep"]["selected_n"]
            assert r["sweep"]["oracle_delta"] == .01 and errors[-1] == 0
            obs = (path.parent / r["observation_file"]).resolve()
            with np.load(obs, allow_pickle=False) as arrays:
                for name, digest in r["observation_hashes"].items():
                    assert array_hash(arrays["image_" + name]) == digest
                assert array_hash(arrays["normalized_proprio"]) == r["normalized_proprio_hash"]
                assert array_hash(arrays["raw_proprio"]) == r["raw_proprio_hash"]
            noise = torch.randn((1, ep["action_horizon"], ep["action_dim"]),
                                generator=torch.Generator().manual_seed(ep["seed"]), dtype=torch.float32)[0]
            assert array_hash(noise) == r["initial_noise_hash"] == r["sweep"]["initial_noise_hash"]
            identity = f"{ep['suite_name']}_task{ep['task_id']:02d}_episode{ep['episode_id']:03d}_chunk{r['control_chunk_index']:04d}"
            states.append({"state_id": identity, "suite": ep["suite_name"], "task_id": ep["task_id"],
                           "episode_id": ep["episode_id"], "chunk": r["control_chunk_index"],
                           "nstar": nstar, "episode_file": str(path.resolve()), "episode_sha256": episode_hash,
                           "observation_file": str(obs), "observation_sha256": file_hash(obs),
                           "noise_hash": array_hash(noise), "seed": ep["seed"],
                           "episode": ep, "replan": r})
    if seen != expected or len(states) != 550:
        raise ValueError("Expected exactly 36 episodes / 550 primary states")
    return states


def extract(state, cfg, model, processor, capture):
    from eval_libero_single import DEFAULT_PROMPT, _images_to_model_input
    ep, r = state["episode"], state["replan"]
    if str(cfg.ckpt) != ep["policy_checkpoint"]:
        raise AssertionError("Checkpoint mismatch")
    with np.load(state["observation_file"], allow_pickle=False) as obs:
        images = {name.removeprefix("image_"): obs[name].copy() for name in obs.files if name.startswith("image_")}
        proprio = torch.from_numpy(obs["normalized_proprio"].copy())
    height, width = map(int, cfg.data.train.video_size)
    image = _images_to_model_input(images, cfg, processor, width, height, "cuda", model.torch_dtype)
    noise = torch.randn((1, ep["action_horizon"], ep["action_dim"]),
                        generator=torch.Generator().manual_seed(ep["seed"]), dtype=torch.float32)[0]
    assert array_hash(noise) == state["noise_hash"]
    assert array_hash(proprio) == r["normalized_proprio_hash"]
    capture.expected_noise = noise
    calls_before = capture.calls
    with torch.no_grad():
        pred = model.infer_action(
            prompt=DEFAULT_PROMPT.format(task=ep["task_description"]), input_image=image,
            action_horizon=ep["action_horizon"], proprio=proprio,
            negative_prompt="", text_cfg_scale=1.0, num_inference_steps=1,
            sigma_shift=ep["evaluation_settings"]["sigma_shift"], initial_noise=noise,
            seed=None, rand_device="cpu", tiled=False, compile_action_infer=True,
            return_sampling_metadata=True, action_feature_layers=(29,),
        )
    sampling = pred["sampling"]
    assert sampling["actual_nfe"] == 1 and capture.calls == calls_before + 1
    assert sampling["timesteps"].tolist() == [1000.0]
    assert array_hash(sampling["initial_noise"]) == state["noise_hash"]
    torch.testing.assert_close(sampling["initial_flow_state"], noise, rtol=0, atol=0)
    assert capture.last["hidden_token_dispersion"].shape == (1,)
    score = float(capture.last["hidden_token_dispersion"][0])
    if not np.isfinite(score):
        raise AssertionError("Nonfinite token_dispersion_l29")
    return {key: state[key] for key in ("state_id", "suite", "task_id", "episode_id", "chunk", "nstar")} | {"score": score}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    states = inventory(args.oracle)
    public = [{k: v for k, v in s.items() if k not in ("episode", "replan")} for s in states]
    (args.output / "primary_inventory.json").write_text(json.dumps(public, indent=2))
    print(f"Primary inventory verified: {len(states)} states / 36 episodes", flush=True)
    if args.inventory_only:
        return
    from extract_first_step_scalar_audit import FirstStepCapture
    from followup_refinement_audit import load_runtime, write_json

    class CheckedCapture(FirstStepCapture):
        def __call__(self, **kwargs):
            latent = kwargs["latents_action"]
            expected = self.expected_noise[None].to(device=latent.device, dtype=latent.dtype)
            torch.testing.assert_close(latent, expected, rtol=0, atol=0)
            assert kwargs["timestep_action"].item() == 1000
            self.first_input_hashes = {name: array_hash(kwargs[name]) for name in
                                       ("latents_action", "timestep_action", "context", "context_mask", "action_attention_mask")}
            self.first_input_hashes["video_cache_k"] = [array_hash(x) for x in kwargs["video_cache_k"]]
            self.first_input_hashes["video_cache_v"] = [array_hash(x) for x in kwargs["video_cache_v"]]
            return super().__call__(**kwargs)

    cfg, model, processor = load_runtime(args.output / "runtime")
    capture = CheckedCapture(model, layers=(29,))
    model._denoise_action_features_compiled = capture
    selected = [next(s for s in states if s["suite"] == suite) for suite in SUITES] if args.preflight_only else states
    rows = []
    for index, state in enumerate(selected):
        path = args.output / "metadata" / (state["state_id"] + ".json")
        if path.exists():
            saved = json.loads(path.read_text())
            assert saved["episode_sha256"] == state["episode_sha256"]
            assert saved["observation_sha256"] == state["observation_sha256"]
            row = saved["row"]
            assert row["nstar"] == state["nstar"] and row["state_id"] == state["state_id"]
        else:
            row = extract(state, cfg, model, processor, capture)
            write_json(path, {"row": row, "episode_sha256": state["episode_sha256"],
                              "observation_sha256": state["observation_sha256"], "noise_hash": state["noise_hash"],
                              "first_forward_input_hashes": capture.first_input_hashes,
                              "actual_action_nfe": 1, "sigma": 1.0, "oracle_sweep_rerun": False,
                              "score_definition": "mean_feature sqrt(mean_token((post_hidden_l29 - token_mean)^2))"})
        rows.append(row)
        print(f"FIRST_ONLY {index + 1}/{len(selected)} {state['state_id']} score={row['score']:.6g}", flush=True)
    write_csv(args.output / ("preflight_states.csv" if args.preflight_only else "states.csv"), rows)
    write_json(args.output / ("PREFLIGHT_COMPLETE.json" if args.preflight_only else "RAW_COMPLETE.json"),
               {"states": len(rows), "primary_delta": .01, "action_nfe_per_state": 1,
                "score": "token_dispersion_l29", "oracle_sweep_rerun": False, "environment_execution": False})


if __name__ == "__main__":
    main()
