"""Instrumentation for the Fast-WAM adaptive-refinement feasibility audit.

The audit is deliberately inference-only.  The action used by the environment is
always the normal cold-start, full-NFE prediction made before any oracle calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


AUDIT_SCHEMA_VERSION = 1


def audit_enabled(cfg) -> bool:
    section = cfg.get("AUDIT")
    return section is not None and bool(section.get("enabled", False))


def _as_float_list(values) -> list[float]:
    return [float(value) for value in values]


def _as_int_list(values) -> list[int]:
    return [int(value) for value in values]


def _tensor_list(value: torch.Tensor | np.ndarray) -> list:
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(value).tolist()


def build_zero_filled_action_prior(
    previous_action: torch.Tensor | np.ndarray,
    executed_actions: int,
    action_horizon: int,
) -> tuple[torch.Tensor, int]:
    """Align the old tail and fill newly exposed far-future positions with zero.

    Zero is in normalized action space.  This intentionally simple rule avoids
    introducing an extrapolator into a feasibility experiment.
    """

    previous = torch.as_tensor(previous_action, dtype=torch.float32, device="cpu")
    if previous.ndim != 2:
        raise ValueError(f"previous_action must be [H,D], got {tuple(previous.shape)}")
    if previous.shape[0] != action_horizon:
        raise ValueError(
            f"previous_action horizon {previous.shape[0]} differs from {action_horizon}"
        )
    executed_actions = int(executed_actions)
    if not 0 < executed_actions <= action_horizon:
        raise ValueError(
            f"executed_actions must be in [1, {action_horizon}], got {executed_actions}"
        )
    overlap = action_horizon - executed_actions
    prior = torch.zeros_like(previous)
    if overlap:
        prior[:overlap] = previous[executed_actions:]
    return prior, overlap


def _inference_without_metadata(model, infer_kwargs: dict[str, Any], **overrides) -> torch.Tensor:
    kwargs = dict(infer_kwargs)
    kwargs.update(overrides)
    kwargs["return_sampling_metadata"] = False
    return model.infer_action(**kwargs)["action"].detach().to(device="cpu", dtype=torch.float32)


def run_oracle_grid(
    *,
    model,
    infer_kwargs: dict[str, Any],
    baseline_action: torch.Tensor,
    baseline_sampling: dict[str, Any],
    previous_replan: Optional[dict[str, Any]],
    cfg,
) -> dict[str, Any]:
    """Run same-noise cold-NFE and previous-tail warm-start interventions."""

    section = cfg.AUDIT
    n_max = int(infer_kwargs["num_inference_steps"])
    cold_nfe = sorted(set(_as_int_list(section.get("cold_nfe", range(1, n_max + 1)))))
    warm_nfe = sorted(set(_as_int_list(section.get("warm_nfe", [2, 4, 6, n_max]))))
    warm_sigmas = sorted(set(_as_float_list(section.get("warm_sigmas", [0, 0.25, 0.5, 0.75, 1]))))
    if any(n <= 0 or n > n_max for n in cold_nfe + warm_nfe):
        raise ValueError(f"AUDIT NFE values must be in [1, {n_max}]")
    if any(sigma < 0.0 or sigma > 1.0 for sigma in warm_sigmas):
        raise ValueError("AUDIT warm_sigmas values must be in [0, 1]")

    baseline = baseline_action.detach().to(device="cpu", dtype=torch.float32)
    initial_noise = baseline_sampling["initial_noise"].detach().to(
        device="cpu", dtype=torch.float32
    )
    cold_actions: dict[int, torch.Tensor] = {}
    cold_records = []
    for nfe in cold_nfe:
        if nfe == n_max:
            action = baseline
        else:
            action = _inference_without_metadata(
                model,
                infer_kwargs,
                num_inference_steps=nfe,
                initial_noise=initial_noise,
                action_prior=None,
                start_sigma=1.0,
                seed=None,
            )
        cold_actions[nfe] = action
        cold_records.append(
            {
                "nfe": nfe,
                "actual_nfe": nfe,
                "normalized_action": _tensor_list(action),
            }
        )

    result: dict[str, Any] = {
        "same_initial_noise": True,
        "cold": cold_records,
        "warm": [],
    }
    if previous_replan is None:
        result["warm_unavailable_reason"] = "first control chunk has no previous plan"
        return result

    previous_full = torch.as_tensor(
        previous_replan["baseline"]["normalized_action"], dtype=torch.float32
    )
    previous_executed = int(previous_replan["num_actions_executed"])
    prior, overlap = build_zero_filled_action_prior(
        previous_full,
        executed_actions=previous_executed,
        action_horizon=int(baseline.shape[0]),
    )
    result["warm_prior"] = {
        "rule": "old normalized tail left-aligned; newly exposed suffix zero-filled",
        "previous_executed_actions": previous_executed,
        "overlap": overlap,
        "normalized_action_prior": _tensor_list(prior),
    }

    direct_prior_action: Optional[torch.Tensor] = None
    for start_sigma in warm_sigmas:
        for nfe in warm_nfe:
            if start_sigma == 1.0 and nfe in cold_actions:
                action = cold_actions[nfe]
                actual_nfe = nfe
            elif start_sigma == 0.0:
                if direct_prior_action is None:
                    direct_prior_action = prior
                action = direct_prior_action
                actual_nfe = 0
            else:
                action = _inference_without_metadata(
                    model,
                    infer_kwargs,
                    num_inference_steps=nfe,
                    initial_noise=initial_noise,
                    action_prior=prior,
                    start_sigma=start_sigma,
                    seed=None,
                )
                actual_nfe = nfe
            result["warm"].append(
                {
                    "start_sigma": start_sigma,
                    "requested_nfe": nfe,
                    "actual_nfe": actual_nfe,
                    "normalized_action": _tensor_list(action),
                }
            )
    return result


class AuditEpisodeRecorder:
    """Durably record one episode without changing the control action path."""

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
        n_max: int,
        seed: Optional[int],
        source_commit: str,
        save_observations: bool,
    ):
        stem = f"{suite_name}_task{task_id:02d}_episode{episode_id:03d}"
        self.root = output_root / "adaptive_refinement_audit"
        self.observation_dir = self.root / "observations" / stem
        self.episode_path = self.root / "episodes" / f"{stem}.json"
        self.episode_path.parent.mkdir(parents=True, exist_ok=True)
        if save_observations:
            self.observation_dir.mkdir(parents=True, exist_ok=True)
        self.save_observations = save_observations
        self.oracle_replans = 0
        self.payload: dict[str, Any] = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "official_source_commit": source_commit,
            "suite_name": suite_name,
            "task_id": int(task_id),
            "episode_id": int(episode_id),
            "task_description": task_description,
            "initial_state": _tensor_list(initial_state),
            "baseline_control_invariant": (
                "environment actions come only from the cold-start full-NFE prediction "
                "computed before oracle interventions"
            ),
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "configured_replan_steps": int(replan_steps),
            "n_max": int(n_max),
            "seed": None if seed is None else int(seed),
            "replans": [],
        }

    @property
    def previous_replan(self) -> Optional[dict[str, Any]]:
        replans = self.payload["replans"]
        return replans[-1] if replans else None

    def should_run_oracle(self, cfg, control_chunk_index: int) -> bool:
        stride = max(1, int(cfg.AUDIT.get("oracle_stride", 1)))
        maximum = int(cfg.AUDIT.get("max_oracle_replans_per_episode", -1))
        if control_chunk_index % stride != 0:
            return False
        return maximum < 0 or self.oracle_replans < maximum

    def begin_replan(
        self,
        *,
        env_step: int,
        normalized_action: torch.Tensor,
        execution_action: np.ndarray,
        sampling: dict[str, Any],
        raw_images: dict[str, Any],
        raw_proprio: np.ndarray,
        normalized_proprio: torch.Tensor,
        oracle: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        index = len(self.payload["replans"])
        observation_file = None
        if self.save_observations:
            observation_path = self.observation_dir / f"replan_{index:04d}.npz"
            arrays = {f"image_{key}": np.asarray(value) for key, value in raw_images.items()}
            arrays["raw_proprio"] = np.asarray(raw_proprio, dtype=np.float32)
            arrays["normalized_proprio"] = np.asarray(
                normalized_proprio.detach().to(device="cpu", dtype=torch.float32)
            )
            np.savez_compressed(observation_path, **arrays)
            observation_file = os.path.relpath(observation_path, self.episode_path.parent)

        record = {
            "control_chunk_index": index,
            "env_step": int(env_step),
            "observation_file": observation_file,
            "baseline": {
                "normalized_action": _tensor_list(normalized_action),
                "execution_action": _tensor_list(execution_action),
                "initial_noise": _tensor_list(sampling["initial_noise"]),
                "initial_flow_state": _tensor_list(sampling["initial_flow_state"]),
                "start_sigma": float(sampling["start_sigma"]),
                "requested_nfe": int(sampling["requested_nfe"]),
                "actual_nfe": int(sampling["actual_nfe"]),
                "timesteps": _tensor_list(sampling["timesteps"]),
                "deltas": _tensor_list(sampling["deltas"]),
            },
            "oracle": oracle,
            "executed_actions": [],
            "num_actions_executed": 0,
            "terminated_after_chunk": False,
        }
        self.payload["replans"].append(record)
        if oracle is not None:
            self.oracle_replans += 1
        return record

    def add_executed_action(self, action) -> None:
        record = self.payload["replans"][-1]
        record["executed_actions"].append(_tensor_list(np.asarray(action, dtype=np.float32)))
        record["num_actions_executed"] += 1

    def finalize(self, *, success: bool, final_env_step: int) -> Path:
        if self.payload["replans"]:
            self.payload["replans"][-1]["terminated_after_chunk"] = True
        self.payload["success"] = bool(success)
        self.payload["final_env_step"] = int(final_env_step)
        temporary = self.episode_path.with_name(f".{self.episode_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.payload, indent=2), encoding="utf-8")
        os.replace(temporary, self.episode_path)
        return self.episode_path
