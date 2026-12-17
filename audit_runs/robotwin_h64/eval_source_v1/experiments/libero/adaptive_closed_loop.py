"""Phase-3 closed-loop adapter for the unchanged Phase-2 controller."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adaptive_replay_core import ATOL, RTOL, RHO_MAX, run_adaptive_trajectory
from run_local_integration_error_gpu import Capture, FrozenField


SCHEMA_VERSION = 1


def adaptive_integration_enabled(cfg) -> bool:
    section = cfg.get("ADAPTIVE_INTEGRATION")
    enabled = section is not None and bool(section.get("enabled", False))
    if enabled:
        expected = {"atol": ATOL, "rtol": RTOL, "rho_max": RHO_MAX}
        actual = {key: float(section.get(key)) for key in expected}
        if actual != expected:
            raise ValueError(
                f"Phase-3 controller is frozen; expected {expected}, got {actual}."
            )
    return enabled


def array_hash(value: torch.Tensor | np.ndarray) -> str:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_step(step: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in step.items():
        if isinstance(value, np.bool_):
            value = bool(value)
        elif isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)
        result[key] = value
    return result


def run_adaptive_inference(*, model, infer_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Run exactly the Phase-2 controller for one closed-loop planning call."""
    kwargs = dict(infer_kwargs)
    requested = int(kwargs.pop("num_inference_steps"))
    if requested != 10:
        raise ValueError("Phase 3 requires the released Fixed-10 schedule as bootstrap reference.")
    if float(kwargs.get("start_sigma", 1.0)) != 1.0:
        raise ValueError("Adaptive integration must start at sigma=1.")
    if kwargs.get("action_prior") is not None:
        raise ValueError("Phase 3 does not use an action prior.")
    # The Phase-2 implementation captures the first uncompiled denoiser call and
    # then evaluates every later velocity at its newly generated adaptive state.
    # Compilation changes execution mechanics only; keep it disabled exactly as
    # in the frozen Phase-2 replay.
    kwargs["compile_action_infer"] = False
    kwargs["return_sampling_metadata"] = True

    original = model._denoise_action_with_video_cache
    capture = Capture(original)
    model._denoise_action_with_video_cache = capture
    try:
        with torch.no_grad():
            first = model.infer_action(**kwargs, num_inference_steps=1)
    finally:
        model._denoise_action_with_video_cache = original
    if capture.saved is None or capture.first_velocity is None:
        raise RuntimeError("Failed to capture the first Action-DiT evaluation.")
    if int(first["sampling"]["actual_nfe"]) != 1:
        raise AssertionError("Bootstrap inference did not use exactly one Action-DiT evaluation.")

    noise = first["sampling"]["initial_noise"].detach().to(
        device="cpu", dtype=torch.float32
    ).numpy()
    sigma_shift = kwargs.get("sigma_shift")
    proper10 = model.infer_action_scheduler.build_inference_schedule(
        10,
        torch.device("cpu"),
        torch.float32,
        shift_override=sigma_shift,
    )[0].numpy() / float(model.infer_action_scheduler.num_train_timesteps)
    proper10 = np.r_[proper10, 0.0].astype(np.float64)
    field = FrozenField(model, capture, noise)
    adaptive = run_adaptive_trajectory(
        field,
        noise,
        proper10,
        first_velocity=capture.first_velocity,
        rho_max=RHO_MAX,
    )
    if field.network_calls != adaptive["adaptive_nfe"]:
        raise AssertionError("Adaptive NFE does not match real Action-DiT network calls.")
    if adaptive["estimator_extra_nfe"] != 0:
        raise AssertionError("Candidate search unexpectedly used Action-DiT evaluations.")

    sigma = adaptive["sigma"]
    sampling = {
        "initial_noise": torch.from_numpy(noise.copy()),
        "initial_flow_state": torch.from_numpy(noise.copy()),
        "start_sigma": 1.0,
        "requested_nfe": "adaptive",
        "actual_nfe": int(adaptive["adaptive_nfe"]),
        "timesteps": torch.from_numpy((sigma[:-1] * 1000.0).astype(np.float32)),
        "deltas": torch.from_numpy(np.diff(sigma).astype(np.float32)),
    }
    controller = {
        "atol": ATOL,
        "rtol": RTOL,
        "rho_max": RHO_MAX,
        "bootstrap_q": float(proper10[0] - proper10[1]),
        "proper10_sigma": proper10.tolist(),
        "sigma": sigma.tolist(),
        "steps": [_json_step(step) for step in adaptive["steps"]],
        "estimator_extra_nfe": 0,
        "real_action_dit_nfe": int(adaptive["adaptive_nfe"]),
    }
    return {
        "action": torch.from_numpy(adaptive["x"][-1].copy()),
        "sampling": sampling,
        "adaptive_controller": controller,
    }


class AdaptiveEpisodeRecorder:
    """Durably record the complete adaptive closed-loop episode."""

    def __init__(
        self,
        *,
        output_root: Path,
        suite_name: str,
        task_id: int,
        episode_id: int,
        task_description: str,
        initial_state,
        action_horizon: int,
        action_dim: int,
        replan_steps: int,
        seed: int | None,
        source_commit: str,
        policy_checkpoint: str,
        evaluation_settings: dict[str, Any],
    ):
        stem = f"{suite_name}_task{task_id:02d}_episode{episode_id:03d}"
        root = output_root / "adaptive_closed_loop" / "episodes"
        root.mkdir(parents=True, exist_ok=True)
        self.episode_path = root / f"{stem}.json"
        if self.episode_path.exists():
            raise FileExistsError(f"Refusing to overwrite adaptive episode: {self.episode_path}")
        self.payload = {
            "schema_version": SCHEMA_VERSION,
            "method": "adaptive_phase2_unchanged",
            "suite_name": suite_name,
            "task_id": int(task_id),
            "episode_id": int(episode_id),
            "task_description": task_description,
            "initial_state_hash": array_hash(initial_state),
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "replan_steps": int(replan_steps),
            "seed": None if seed is None else int(seed),
            "source_commit": source_commit,
            "policy_checkpoint": policy_checkpoint,
            "controller": {"atol": ATOL, "rtol": RTOL, "rho_max": RHO_MAX},
            "evaluation_settings": evaluation_settings,
            "replans": [],
        }

    def begin_replan(
        self,
        *,
        env_step: int,
        normalized_action: torch.Tensor,
        execution_action: np.ndarray,
        sampling: dict[str, Any],
        controller: dict[str, Any],
    ) -> None:
        index = len(self.payload["replans"])
        nfe = int(sampling["actual_nfe"])
        if nfe != int(controller["real_action_dit_nfe"]):
            raise AssertionError("Recorder received inconsistent adaptive NFE.")
        self.payload["replans"].append({
            "control_chunk_index": index,
            "env_step": int(env_step),
            "adaptive_nfe": nfe,
            "initial_noise_hash": array_hash(sampling["initial_noise"]),
            "normalized_action": np.asarray(normalized_action, dtype=np.float32).tolist(),
            "execution_action": np.asarray(execution_action, dtype=np.float32).tolist(),
            "controller": controller,
            "executed_actions": [],
            "num_actions_executed": 0,
            "terminated_after_chunk": False,
        })

    def add_executed_action(self, action) -> None:
        row = self.payload["replans"][-1]
        row["executed_actions"].append(np.asarray(action, dtype=np.float32).tolist())
        row["num_actions_executed"] += 1

    def finalize(self, *, success: bool, final_env_step: int, termination_reason: str) -> Path:
        if self.payload["replans"]:
            self.payload["replans"][-1]["terminated_after_chunk"] = True
        self.payload.update(
            success=bool(success),
            final_env_step=int(final_env_step),
            termination_reason=termination_reason,
            num_plans=len(self.payload["replans"]),
            total_action_dit_nfe=sum(row["adaptive_nfe"] for row in self.payload["replans"]),
        )
        temporary = self.episode_path.with_name(f".{self.episode_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.episode_path)
        return self.episode_path
