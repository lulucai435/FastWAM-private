"""Closed-loop oracle dynamic-N instrumentation for Fast-WAM LIBERO evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


SCHEMA_VERSION = 1


def oracle_dynamic_n_enabled(cfg) -> bool:
    section = cfg.get("ORACLE_DYNAMIC_N")
    return section is not None and bool(section.get("enabled", False))


def oracle_mode(cfg) -> str:
    mode = str(cfg.ORACLE_DYNAMIC_N.get("mode", "oracle")).lower()
    if mode not in {"fixed", "oracle"}:
        raise ValueError("ORACLE_DYNAMIC_N.mode must be 'fixed' or 'oracle'.")
    return mode


def array_hash(value: torch.Tensor | np.ndarray) -> str:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _tensor_list(value: torch.Tensor | np.ndarray) -> list:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(value).tolist()


def _rmse(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    difference = candidate.to(torch.float64) - reference.to(torch.float64)
    return float(torch.sqrt(torch.mean(difference.square())).item())


def _mae(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(candidate.to(torch.float64) - reference.to(torch.float64))).item())


def _sampling_record(sampling: dict[str, Any]) -> dict[str, Any]:
    return {
        "start_sigma": float(sampling["start_sigma"]),
        "requested_nfe": int(sampling["requested_nfe"]),
        "actual_nfe": int(sampling["actual_nfe"]),
        "timesteps": _tensor_list(sampling["timesteps"]),
        "deltas": _tensor_list(sampling["deltas"]),
    }


def run_proper_n_sweep(
    *,
    model,
    infer_kwargs: dict[str, Any],
    reference_action: torch.Tensor,
    reference_sampling: dict[str, Any],
    oracle_delta: float,
    executed_prefix: int,
    n_max: int = 10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Evaluate proper N=1..n_max samplers and return the oracle-selected action."""

    if int(infer_kwargs["num_inference_steps"]) != n_max:
        raise ValueError(f"Reference must use N={n_max}.")
    if float(reference_sampling["start_sigma"]) != 1.0:
        raise ValueError("Reference sampler must start at sigma=1.")
    if int(reference_sampling["actual_nfe"]) != n_max:
        raise ValueError(f"Reference actual NFE must be {n_max}.")
    if oracle_delta <= 0:
        raise ValueError("oracle_delta must be positive.")

    reference = reference_action.detach().to(device="cpu", dtype=torch.float32)
    prefix = min(int(executed_prefix), int(reference.shape[0]))
    if prefix <= 0:
        raise ValueError("executed_prefix must be positive.")
    initial_noise = reference_sampling["initial_noise"].detach().to(device="cpu", dtype=torch.float32)
    candidates: list[dict[str, Any]] = []
    selected_n: Optional[int] = None
    selected_action: Optional[torch.Tensor] = None

    for nfe in range(1, n_max + 1):
        if nfe == n_max:
            action = reference
            sampling = reference_sampling
        else:
            kwargs = dict(infer_kwargs)
            kwargs.update(
                num_inference_steps=nfe,
                initial_noise=initial_noise,
                action_prior=None,
                start_sigma=1.0,
                seed=None,
                return_sampling_metadata=True,
            )
            prediction = model.infer_action(**kwargs)
            action = prediction["action"].detach().to(device="cpu", dtype=torch.float32)
            sampling = prediction["sampling"]

        if int(sampling["actual_nfe"]) != nfe:
            raise AssertionError(f"Candidate N={nfe} reported actual_nfe={sampling['actual_nfe']}.")
        timesteps = torch.as_tensor(sampling["timesteps"], dtype=torch.float32)
        deltas = torch.as_tensor(sampling["deltas"], dtype=torch.float32)
        if timesteps.numel() != nfe or deltas.numel() != nfe:
            raise AssertionError(f"Candidate N={nfe} has an invalid schedule length.")
        if not torch.isclose(timesteps[0], torch.tensor(1000.0), atol=1e-3, rtol=0):
            raise AssertionError(f"Candidate N={nfe} does not start at sigma=1.")
        # The released policy executes the schedule in model dtype.  In bf16 the
        # individually rounded deltas can sum to roughly -1 +/- 1e-3 even though
        # the underlying float32 sigma grid has exact endpoints 1 and 0.
        if not torch.all(deltas < 0) or not torch.isclose(
            deltas.sum(), torch.tensor(-1.0), atol=2e-3, rtol=0
        ):
            raise AssertionError(f"Candidate N={nfe} does not reach sigma=0.")

        full_rmse = _rmse(action, reference)
        record = {
            "nfe": nfe,
            "normalized_action": _tensor_list(action),
            "full_rmse": full_rmse,
            "executed_prefix_rmse": _rmse(action[:prefix], reference[:prefix]),
            "arm_rmse": _rmse(action[:, :-1], reference[:, :-1]),
            "executed_prefix_arm_rmse": _rmse(action[:prefix, :-1], reference[:prefix, :-1]),
            "gripper_mae": _mae(action[:, -1], reference[:, -1]),
            "executed_prefix_gripper_mae": _mae(action[:prefix, -1], reference[:prefix, -1]),
            "sampling": _sampling_record(sampling),
        }
        candidates.append(record)
        if selected_n is None and full_rmse < oracle_delta:
            selected_n = nfe
            selected_action = action

    if selected_n is None or selected_action is None:
        raise AssertionError("N=n_max must exactly match its own reference.")
    return selected_action, {
        "oracle_delta": float(oracle_delta),
        "metric": "normalized_full_horizon_action_rmse",
        "threshold_operator": "strict_less_than",
        "executed_prefix": prefix,
        "initial_noise_hash": array_hash(initial_noise),
        "selected_n": selected_n,
        "candidates": candidates,
    }


class OracleEpisodeRecorder:
    """Durably record fixed-N or oracle-N closed-loop episode provenance."""

    def __init__(
        self,
        *,
        output_root: Path,
        mode: str,
        suite_name: str,
        task_id: int,
        episode_id: int,
        task_description: str,
        initial_state,
        action_horizon: int,
        action_dim: int,
        replan_steps: int,
        seed: Optional[int],
        source_commit: str,
        policy_checkpoint: str,
        evaluation_settings: dict[str, Any],
        oracle_delta: float,
        save_observations: bool,
    ):
        stem = f"{suite_name}_task{task_id:02d}_episode{episode_id:03d}"
        root = output_root / "oracle_dynamic_n_audit" / mode
        self.episode_path = root / "episodes" / f"{stem}.json"
        self.observation_dir = root / "observations" / stem
        self.episode_path.parent.mkdir(parents=True, exist_ok=True)
        if save_observations:
            self.observation_dir.mkdir(parents=True, exist_ok=True)
        self.save_observations = save_observations
        self.payload = {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "suite_name": suite_name,
            "task_id": int(task_id),
            "episode_id": int(episode_id),
            "task_description": task_description,
            "initial_state": _tensor_list(initial_state),
            "initial_state_hash": array_hash(initial_state),
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "replan_steps": int(replan_steps),
            "seed": None if seed is None else int(seed),
            "source_commit": source_commit,
            "policy_checkpoint": policy_checkpoint,
            "evaluation_settings": evaluation_settings,
            "oracle_delta": float(oracle_delta),
            "replans": [],
        }

    def begin_replan(
        self,
        *,
        env_step: int,
        raw_images: dict[str, Any],
        raw_proprio: np.ndarray,
        normalized_proprio: torch.Tensor,
        reference_action: torch.Tensor,
        reference_sampling: dict[str, Any],
        selected_normalized_action: torch.Tensor,
        selected_execution_action: np.ndarray,
        sweep: Optional[dict[str, Any]],
    ) -> None:
        index = len(self.payload["replans"])
        observation_file = None
        observation_hashes = {key: array_hash(value) for key, value in raw_images.items()}
        if self.save_observations:
            path = self.observation_dir / f"replan_{index:04d}.npz"
            arrays = {f"image_{key}": np.asarray(value) for key, value in raw_images.items()}
            arrays["raw_proprio"] = np.asarray(raw_proprio, dtype=np.float32)
            arrays["normalized_proprio"] = np.asarray(normalized_proprio.detach().cpu(), dtype=np.float32)
            np.savez_compressed(path, **arrays)
            observation_file = os.path.relpath(path, self.episode_path.parent)
        # In fixed mode ``sweep`` is intentionally absent.  Record the actual
        # proper-N sampler length rather than assuming the historical N=10
        # baseline; the matched fixed-N study also evaluates N=5,6,7 here.
        selected_n = (
            int(reference_sampling["actual_nfe"])
            if sweep is None
            else int(sweep["selected_n"])
        )
        self.payload["replans"].append({
            "control_chunk_index": index,
            "env_step": int(env_step),
            "observation_file": observation_file,
            "observation_hashes": observation_hashes,
            "raw_proprio_hash": array_hash(raw_proprio),
            "normalized_proprio_hash": array_hash(normalized_proprio),
            "initial_noise_hash": array_hash(reference_sampling["initial_noise"]),
            "reference": {
                "normalized_action": _tensor_list(reference_action),
                "sampling": _sampling_record(reference_sampling),
            },
            "sweep": sweep,
            "selected_n": selected_n,
            "selected_normalized_action": _tensor_list(selected_normalized_action),
            "selected_execution_action": _tensor_list(selected_execution_action),
            "executed_actions": [],
            "num_actions_executed": 0,
            "terminated_after_chunk": False,
        })

    def add_executed_action(self, action) -> None:
        record = self.payload["replans"][-1]
        record["executed_actions"].append(_tensor_list(np.asarray(action, dtype=np.float32)))
        record["num_actions_executed"] += 1

    def finalize(self, *, success: bool, final_env_step: int, termination_reason: str) -> Path:
        if self.payload["replans"]:
            self.payload["replans"][-1]["terminated_after_chunk"] = True
        for index, record in enumerate(self.payload["replans"]):
            record["episode_success"] = bool(success)
            record["termination_reason"] = (
                termination_reason if index == len(self.payload["replans"]) - 1 else None
            )
        self.payload["success"] = bool(success)
        self.payload["final_env_step"] = int(final_env_step)
        self.payload["termination_reason"] = termination_reason
        temporary = self.episode_path.with_name(f".{self.episode_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.payload, indent=2), encoding="utf-8")
        os.replace(temporary, self.episode_path)
        return self.episode_path
