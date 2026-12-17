"""Extract training-free statistics from the existing first Action-DiT forward.

The audit wrapper is installed only while the normal NFE10 sampler executes its
first sigma=1 Action-DiT call.  Its identically configured compiled graph mirrors
the normal feature denoiser and additionally returns only the five selected hidden
tensors.  The wrapper immediately reduces and releases those transient tensors
while capturing the already-produced velocity.  No extra denoiser call is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from extract_current_action_nstar_audit import ACTION_FEATURE_LAYERS
from extract_feature_nstar_audit import audited_states, load_labels
from followup_refinement_audit import array_hash, load_episodes, load_runtime, rmse, write_json
from fastwam.models.wan22.wan_video_dit import flash_attention


MODEL_SOURCE_HASHES = {
    "src/fastwam/models/wan22/fastwam.py": "76f4276a0dbb7c414838205f042adc14a26cc812528781606caa0a1939b4c4cd",
    "src/fastwam/models/wan22/mot.py": "7c4c9036843ae07fcd17770778d176ebebc5cc27247ba4be5f31ff71b5d67643",
    "src/fastwam/models/wan22/schedulers/scheduler_continuous.py": "73d4fe6e435697c8f425c6f628ed14fa3d6c3cfc48d2bb808ffb674dbd44691d",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct_first_clean_action(scheduler, x_sigma, velocity, sigma: float):
    """Follow the scheduler's actual `x_next = x + velocity * delta` convention."""
    delta_to_zero = torch.as_tensor(-float(sigma), dtype=x_sigma.dtype, device=x_sigma.device)
    return scheduler.step(velocity, delta_to_zero, x_sigma)


class FirstStepCapture:
    """Audit-only callable substituted for the existing first-feature denoiser."""

    def __init__(self, model, layers=ACTION_FEATURE_LAYERS):
        self.model = model
        self.layers = tuple(layers)
        self.compiled_denoise = torch.compile(
            self._denoise_action_with_selected_hidden,
            mode="reduce-overhead",
            fullgraph=True,
        )
        self.last = None
        self.calls = 0

    def __call__(self, **kwargs):
        velocity, all_pooled, selected_hidden = self.compiled_denoise(**kwargs)
        if len(all_pooled) <= max(self.layers):
            raise AssertionError(
                f"Expected hidden layer {max(self.layers)}, got {len(all_pooled)} layers"
            )
        hidden_pooled = torch.stack([all_pooled[layer][0] for layer in self.layers])
        selected_float = [hidden[0].detach().float() for hidden in selected_hidden]
        hidden_rms = torch.stack(
            [hidden.square().mean().sqrt() for hidden in selected_float]
        )
        token_dispersion = torch.stack([
            (hidden - hidden.mean(dim=0, keepdim=True)).square()
            .mean(dim=0).sqrt().mean()
            for hidden in selected_float
        ])
        velocity_float = velocity[0].detach().float()
        velocity_stats = torch.stack((
            velocity_float.mean(dim=0),
            velocity_float.std(dim=0, unbiased=False),
            velocity_float.square().mean(dim=0).sqrt(),
            velocity_float.abs().amax(dim=0),
        ))
        self.last = dict(
            velocity=velocity_float.to(device="cpu", dtype=torch.float32),
            velocity_stats=velocity_stats.to(device="cpu", dtype=torch.float32),
            hidden_pooled=hidden_pooled.to(device="cpu", dtype=torch.float32),
            hidden_rms=hidden_rms.detach().to(device="cpu", dtype=torch.float32),
            hidden_token_dispersion=token_dispersion.detach().to(
                device="cpu", dtype=torch.float32
            ),
        )
        self.calls += 1
        return velocity, all_pooled

    def _denoise_action_with_selected_hidden(
        self,
        latents_action,
        timestep_action,
        context,
        context_mask,
        video_cache_k,
        video_cache_v,
        action_attention_mask,
    ):
        model = self.model
        (
            action_tokens,
            _t,
            action_t_mod,
            action_context,
            action_context_mask,
            action_freqs,
        ) = model.action_expert.prepare(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens, pooled, selected_hidden = self._forward_action_with_selected_hidden(
            action_tokens=action_tokens,
            action_freqs=action_freqs,
            action_t_mod=action_t_mod,
            action_context=action_context,
            action_context_mask=action_context_mask,
            video_cache_k=video_cache_k,
            video_cache_v=video_cache_v,
            action_attention_mask=action_attention_mask,
        )
        return model.action_expert.post(action_tokens), pooled, selected_hidden

    def _forward_action_with_selected_hidden(
        self,
        action_tokens,
        action_freqs,
        action_t_mod,
        action_context,
        action_context_mask,
        video_cache_k,
        video_cache_v,
        action_attention_mask,
    ):
        mot = self.model.mot
        expert = mot.mixtures["action"]
        x = action_tokens
        pooled_features = []
        selected_hidden = []
        for layer_idx in range(mot.num_layers):
            block = expert.blocks[layer_idx]
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                _use_gradient_checkpointing,
            ) = mot._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            mixed = flash_attention(
                q=q_action,
                k=torch.cat([video_cache_k[layer_idx], k_action], dim=1),
                v=torch.cat([video_cache_v[layer_idx], v_action], dim=1),
                num_heads=mot.num_heads,
                ctx_mask=action_attention_mask.to(device=q_action.device),
            )
            x = mot._apply_expert_post_block_tensor(
                block=block,
                residual_x=residual_x,
                mixed_attn_out=mixed,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                context=action_context,
                context_mask=action_context_mask,
            )
            x_float = x.float()
            token_mean = x_float.mean(dim=1)
            pooled_features.append(token_mean)
            if layer_idx in self.layers:
                selected_hidden.append(x)
        return x, pooled_features, selected_hidden


def validate_previous(previous_root: Path, state: dict):
    metadata_path = previous_root / "metadata" / f"{state['identity']}.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["state_id"] != state["identity"]:
        raise AssertionError(f"Previous state mismatch: {metadata_path}")
    if {float(key): int(value) for key, value in metadata["labels"].items()} != state["labels"]:
        raise AssertionError(f"Previous label mismatch: {metadata_path}")
    feature_path = Path(metadata["feature_file"])
    if sha256(feature_path) != metadata["feature_sha256"]:
        raise AssertionError(f"Previous feature checksum mismatch: {feature_path}")
    return metadata, feature_path


def extract_one(state, cfg, model, processor, capture, previous_root: Path, output: Path):
    from eval_libero_single import DEFAULT_PROMPT, _images_to_model_input

    episode, replan = state["episode"], state["replan"]
    previous_metadata, previous_feature_path = validate_previous(previous_root, state)
    observation_path = (Path(episode["source_file"]).parent / replan["observation_file"]).resolve()
    with np.load(observation_path, allow_pickle=False) as observation:
        images = {
            key.removeprefix("image_"): observation[key].copy()
            for key in observation.files if key.startswith("image_")
        }
        normalized_proprio = observation["normalized_proprio"].copy().astype(np.float32)
    height, width = map(int, cfg.data.train.video_size)
    input_image = _images_to_model_input(
        images, cfg, processor, width, height, "cuda", model.torch_dtype
    )
    noise = torch.as_tensor(replan["baseline"]["initial_noise"], dtype=torch.float32)
    calls_before = capture.calls
    inference = model.infer_action(
        prompt=DEFAULT_PROMPT.format(task=episode["task_description"]),
        input_image=input_image,
        action_horizon=episode["action_horizon"],
        proprio=torch.from_numpy(normalized_proprio),
        negative_prompt="", text_cfg_scale=1.0,
        num_inference_steps=10, sigma_shift=5.0,
        initial_noise=noise, seed=None, rand_device="cpu", tiled=False,
        compile_action_infer=True, return_sampling_metadata=True,
        action_feature_layers=ACTION_FEATURE_LAYERS,
    )
    if capture.calls != calls_before + 1 or capture.last is None:
        raise AssertionError("Exactly one existing first Action-DiT call must be captured per state.")
    sampling = inference["sampling"]
    if sampling["actual_nfe"] != 10 or sampling["timesteps"][0].item() != 1000.0:
        raise AssertionError("Expected ordinary NFE10 replay starting at timestep 1000.")
    capture_data = capture.last
    velocity = capture_data["velocity"]
    clean = reconstruct_first_clean_action(
        model.infer_action_scheduler, noise, velocity, sigma=1.0
    ).to(dtype=torch.float32)
    # Verify the recovered sign against the implementation's training target.
    reconstructed_velocity = model.infer_action_scheduler.training_target(
        clean, noise, torch.tensor(1000.0)
    )
    torch.testing.assert_close(reconstructed_velocity, velocity, rtol=1e-5, atol=2e-6)

    action = inference["action"].detach().cpu().float().numpy()
    replay_rmse = rmse(action, replan["baseline"]["normalized_action"])
    if replay_rmse > 0.001:
        raise AssertionError(f"NFE10 replay drift {replay_rmse:.8g}: {state['identity']}")
    api_pooled = inference["action_first_features"]["pooled"].detach().cpu().float()
    torch.testing.assert_close(api_pooled, capture_data["hidden_pooled"], rtol=0, atol=0)
    with np.load(previous_feature_path, allow_pickle=False) as previous:
        previous_pooled = previous["action_pooled"].copy()
    pooled_replay_rmse = rmse(capture_data["hidden_pooled"].numpy(), previous_pooled)

    torch.testing.assert_close(
        capture_data["velocity_stats"],
        inference["action_first_features"]["velocity_stats"],
        rtol=0, atol=0,
    )
    arrays = dict(
        first_velocity=velocity.numpy(),
        first_clean_action=clean.numpy(),
        hidden_pooled=capture_data["hidden_pooled"].numpy(),
        hidden_rms=capture_data["hidden_rms"].numpy(),
        hidden_token_dispersion=capture_data["hidden_token_dispersion"].numpy(),
    )
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise AssertionError(f"Non-finite first-step arrays: {state['identity']}")
    feature_path = output / "states" / f"{state['identity']}.npz"
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = feature_path.with_name(f".{feature_path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, feature_path)
    metadata = dict(
        schema_version=1, state_id=state["identity"],
        suite_name=episode["suite_name"], task_id=episode["task_id"],
        episode_id=episode["episode_id"], control_chunk_index=replan["control_chunk_index"],
        labels={format(tolerance, "g"): value for tolerance, value in state["labels"].items()},
        source_episode=episode["source_file"], observation_file=str(observation_path),
        observation_sha256=sha256(observation_path),
        source_previous_metadata=str((previous_root / "metadata" / f"{state['identity']}.json").resolve()),
        source_previous_feature=str(previous_feature_path.resolve()),
        source_previous_feature_sha256=previous_metadata["feature_sha256"],
        feature_file=str(feature_path.resolve()), feature_sha256=sha256(feature_path),
        input_hashes=dict(image=array_hash(input_image), noise=array_hash(noise),
                          normalized_proprio=array_hash(normalized_proprio)),
        first_action_sigma=1.0, first_action_timestep=1000.0,
        action_feature_layers=ACTION_FEATURE_LAYERS,
        first_velocity_shape=list(arrays["first_velocity"].shape),
        first_clean_action_shape=list(arrays["first_clean_action"].shape),
        hidden_pooled_shape=list(arrays["hidden_pooled"].shape),
        hidden_summary_shape=[len(ACTION_FEATURE_LAYERS)],
        clean_reconstruction="scheduler.step(velocity, delta=-sigma, x_sigma)",
        flow_training_target="noise - clean_action",
        hidden_tokens_stored=False, extra_action_dit_forwards=0,
        captured_existing_first_forward_calls=1,
        full_nfe_replay_rmse=replay_rmse,
        previous_pooled_replay_rmse=pooled_replay_rmse,
        sampling=dict(start_sigma=sampling["start_sigma"], requested_nfe=sampling["requested_nfe"],
                      actual_nfe=sampling["actual_nfe"], initial_noise_hash=array_hash(sampling["initial_noise"]),
                      timesteps=np.asarray(sampling["timesteps"], dtype=np.float32).tolist()),
        model_source_hashes=MODEL_SOURCE_HASHES,
        source_commit=os.environ.get("FASTWAM_SOURCE_COMMIT", "unknown"),
    )
    write_json(output / "metadata" / f"{state['identity']}.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--previous-action-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    states = audited_states(load_episodes([args.pilot, args.expansion]), labels)
    if len(list((args.previous_action_features / "metadata").glob("*.json"))) != 295:
        raise ValueError("Expected exactly 295 previous first-Action feature states.")
    cfg, model, processor = load_runtime(args.output / "runtime")
    capture = FirstStepCapture(model)
    # infer_action looks for this attribute before compiling; the callable executes
    # the ordinary feature denoiser once with transient audit summaries.
    model._denoise_action_features_compiled = capture
    preflight = [
        next(state for state in states if state["episode"]["suite_name"] == suite)
        for suite in ("libero_10", "libero_spatial")
    ]
    selected = preflight if args.preflight_only else preflight + [s for s in states if s not in preflight]
    completed = []
    with torch.no_grad():
        for index, state in enumerate(selected):
            metadata_path = args.output / "metadata" / f"{state['identity']}.json"
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                if sha256(Path(metadata["feature_file"])) != metadata["feature_sha256"]:
                    raise AssertionError(f"Resume checksum failure: {metadata_path}")
            else:
                metadata = extract_one(
                    state, cfg, model, processor, capture,
                    args.previous_action_features, args.output,
                )
            completed.append(metadata)
            print(
                f"FIRST_STEP_SCALAR {index + 1}/{len(selected)} {state['identity']} "
                f"replay_rmse={metadata['full_nfe_replay_rmse']:.8g} "
                f"pooled_rmse={metadata['previous_pooled_replay_rmse']:.8g}", flush=True,
            )
            if index + 1 == len(preflight):
                write_json(args.output / "PREFLIGHT_COMPLETE.json", dict(
                    states=[row["state_id"] for row in completed],
                    max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
                    max_previous_pooled_replay_rmse=max(row["previous_pooled_replay_rmse"] for row in completed),
                    first_action_sigma=1.0, extra_action_dit_forwards=0,
                    hidden_tokens_stored=False,
                ))
    marker = "PREFLIGHT_COMPLETE.json" if args.preflight_only else "RAW_COMPLETE.json"
    write_json(args.output / marker, dict(
        states=len(completed), expected_states=len(selected),
        max_full_nfe_replay_rmse=max(row["full_nfe_replay_rmse"] for row in completed),
        max_previous_pooled_replay_rmse=max(row["previous_pooled_replay_rmse"] for row in completed),
        first_action_sigma=1.0, extra_action_dit_forwards=0,
        hidden_tokens_stored=False, oracle_rerun=False,
        fastwam_modified_for_this_audit=False, completed_at=time.time(),
    ))


if __name__ == "__main__":
    main()
