"""CPU, causal features for local budget intervention discovery.

Only current proprio/stage state and PREVIOUS plans' actions are read. In
particular the current low/high action is unavailable when choosing a budget.
The simulator geometry is privileged diagnostic information, not a WAM readout.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STATS_PATH = ROOT / "data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json"
JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPPERS = np.array([6, 13])
ARMS = (np.arange(6), np.arange(7, 13))

FEATURE_GROUPS = {
    "history_proprio": [
        "command_consistency_joint_rms_rad", "command_consistency_joint_max_abs_rad",
        "command_consistency_gripper_max_abs", "prior_future_joint_motion_rms_rad",
        "prior_future_joint_motion_max_arm_rms_rad", "prior_future_joint_curvature_rms_rad",
        "prior_future_gripper_closing_max", "prior_future_gripper_opening_max",
        "current_gripper_min", "current_gripper_max",
        "prior_motion_to_executed_motion_ratio", "prior_future_gripper_range_max",
    ],
    "geometry": [
        "nearest_hand_object_distance_m", "nearest_hand_object_xy_distance_m",
        "nearest_hand_height_over_object_m", "approach_progress_m",
        "relative_motion_m", "approach_cosine", "lateral_motion_m",
        "linear_forecast_closest_distance_m", "radial_closing_fraction",
    ],
    "interaction": [
        "object_step_motion_m", "object_height_from_start_m", "hand_contact_candidate",
        "hand_contact_candidate_onset", "table_contact_candidate",
        "nearest_hand_prior_future_gripper_min", "nearest_hand_prior_future_joint_motion_rad",
    ],
    "local_alignment": [
        "object_local_tcp_x_m", "object_local_tcp_y_m", "object_local_tcp_z_m",
        "tcp_x_axis_in_object_x", "tcp_x_axis_in_object_y", "tcp_x_axis_in_object_z",
        "tcp_z_axis_in_object_x", "tcp_z_axis_in_object_y", "tcp_z_axis_in_object_z",
    ],
}

METADATA = {
    "version": "causal_state_and_previous_plan_v2_local_alignment",
    "feature_count": sum(map(len, FEATURE_GROUPS.values())),
    "availability": "Current proprio/stage_observation and previous plan action only; no current/future action, outcomes, budgets, or plan index feature.",
    "normalization": "Separate native global z-score action/state statistics; float32 (x-offset)/scale, std_reg=1e-8; gripper commands clipped to [0,1].",
    "stats_path": str(STATS_PATH),
    "stats_sha256": hashlib.sha256(STATS_PATH.read_bytes()).hexdigest(),
    "units": "Joint features radians; gripper dimensionless opening command (0 closed,1 open); geometry meters per 8-command plan interval, not meters/second.",
    "previous_plan_alignment": "With execute8/H32, previous action[7] was last commanded, and previous action[8:16] forecasts the present plan's next8 commands.",
    "command_consistency_warning": "RoboTwin joint_action contains arm drive targets via get_*_arm_jointState, NOT actual arm qpos. Consistency is not physical tracking error and is expected nearly zero.",
    "exclude_from_prediction": ["command_consistency_joint_rms_rad", "command_consistency_joint_max_abs_rad", "command_consistency_gripper_max_abs"],
    "exclusion_reason": "Keep command consistency as a diagnostic only; standardized floating-point reconstruction noise must not become a learned failure signal.",
    "geometry_warning": "Object actor origin, not surface/grasp distance; simulator privileged state. Hand chosen by current Euclidean distance to primary object; same hand and object used in previous interval.",
    "contact_warning": "Named gripper/table contact candidates, not stable grasp or nonzero force; missing or incomplete contact observation stays None.",
    "forecast_warning": "Linear forecast projects latest relative TCP-object displacement one plan interval, not FK of predicted action and not a physical collision predictor.",
    "local_alignment_added_after_round1": True,
    "local_alignment_scope": "Exploratory addition after examining round1 results; nine current-state features, not preregistered or independent validation.",
    "local_alignment_definition": "For current nearest hand: local position = R_object.T @ (p_tcp-p_object); orientation columns = (R_object.T @ R_tcp)[:,0] and [:,2]. All quaternions are normalized wxyz.",
    "local_alignment_units": "Three signed actor-local coordinates in meters; six dimensionless axis direction cosines in [-1,1].",
    "local_alignment_warning": "Actor/TCP frame axes only, not functionally annotated grasp/contact axes. Asset conventions may differ across tasks; these remain privileged simulator diagnostics.",
    "missing_policy": "Return None for unavailable features, never fill from another scene or a future plan. Grouped evaluation must fit any imputation on training scenes only.",
    "causal_scope": "Feature causality does not make retrospective outcome-selected samples independent validation. Same first state with different window doses must not share a binary treatment label.",
}


@lru_cache(maxsize=1)
def _normalizers():
    data = json.loads(STATS_PATH.read_text())
    result = {}
    for kind in ("state", "action"):
        stats = data[kind]["default"]
        mean = np.asarray(stats["global_mean"], dtype=np.float32)
        std = np.asarray(stats["global_std"], dtype=np.float32)
        scale = np.float32(1.0) / (std + np.float32(1e-8))
        offset = -mean / (std + np.float32(1e-8))
        assert scale.shape == offset.shape == (14,)
        result[kind] = (scale, offset)
    return result


def denormalize(value, kind):
    """Native z-score inverse, with distinct action and state statistics."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != 14 or not np.isfinite(array).all():
        raise ValueError("Expected finite [...,14] normalized values")
    scale, offset = _normalizers()[kind]
    return (array - offset) / scale


def _rms(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values)))


def rotation_wxyz(quaternion):
    """Return local-to-world rotation for a finite nonzero wxyz quaternion."""
    try:
        q = np.asarray(quaternion, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if q.shape != (4,) or not np.isfinite(q).all():
        return None
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return None
    w, x, y, z = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def _object(state):
    if not state or state.get("valid") is False:
        return None, None
    if "object" in state:
        return state["object"].get("name"), state["object"]
    objects = state.get("objects", {})
    # New-task records contain explicit object attributes. Avoid the target when
    # present; no label or future-state selection is used.
    keys = [key for key in objects if key != "target"]
    if len(keys) != 1:
        return None, None
    key = keys[0]
    return key, objects[key]


def _position(obj):
    try:
        p = np.asarray(obj["pose"]["p"], dtype=np.float64)
    except (TypeError, KeyError):
        return None
    return p if p.shape == (3,) and np.isfinite(p).all() else None


def _tcp(state, side):
    try:
        p = np.asarray(state["robot"][side]["tcp_world_pose"][:3], dtype=np.float64)
    except (TypeError, KeyError):
        return None
    return p if p.shape == (3,) and np.isfinite(p).all() else None


def _contacts(state, obj):
    observation = state.get("contact_observation", {}) if state else {}
    if observation.get("complete") is not True:
        return None
    if "object_contact_roles" in state:
        return set(state["object_contact_roles"])
    if obj and obj.get("contact_status") == "observed":
        return set(obj.get("contact_roles", []))
    return None


def extract_features(plans, index):
    """Return numeric-or-None features before ``plans[index]`` inference.

    ``plans[index]['action']`` and all records after index are never accessed.
    This function does not alter its inputs and does not require a GPU/runtime.
    """
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(plans):
        raise ValueError("index must identify an existing plan")
    out = {key: None for values in FEATURE_GROUPS.values() for key in values}
    current = plans[index]
    previous = plans[index - 1] if index else None
    proprio = current.get("proprio")
    state_vector = None
    if proprio is not None:
        state_vector = denormalize(proprio, "state").reshape(-1)
        if state_vector.shape != (14,):
            raise ValueError("Expected one current proprio vector")
        grip = np.clip(state_vector[GRIPPERS], 0, 1)
        out["current_gripper_min"] = float(grip.min())
        out["current_gripper_max"] = float(grip.max())

    old = None
    if previous is not None and previous.get("action") is not None:
        old = denormalize(previous["action"], "action")
        if old.ndim != 2 or old.shape[0] < 16:
            raise ValueError("Expected previous action horizon at least16")
        last, forecast = old[7], old[8:16]
        motion = forecast - last
        out["prior_future_joint_motion_rms_rad"] = _rms(motion[:, JOINTS])
        out["prior_future_joint_motion_max_arm_rms_rad"] = max(_rms(motion[:, arm]) for arm in ARMS)
        out["prior_future_joint_curvature_rms_rad"] = _rms(np.diff(old[7:16, JOINTS], n=2, axis=0))
        grip = np.clip(old[:, GRIPPERS], 0, 1)
        out["prior_future_gripper_closing_max"] = float(max(0.0, np.max(grip[7] - grip[8:16].min(axis=0))))
        out["prior_future_gripper_opening_max"] = float(max(0.0, np.max(grip[8:16].max(axis=0) - grip[7])))
        out["prior_future_gripper_range_max"] = float(np.ptp(grip[8:16], axis=0).max())
        executed_motion = _rms(old[1:8, JOINTS] - old[0, JOINTS])
        out["prior_motion_to_executed_motion_ratio"] = out["prior_future_joint_motion_rms_rad"] / max(executed_motion, 1e-6)
        if state_vector is not None:
            delta = state_vector[JOINTS] - last[JOINTS]
            out["command_consistency_joint_rms_rad"] = _rms(delta)
            out["command_consistency_joint_max_abs_rad"] = float(np.abs(delta).max())
            out["command_consistency_gripper_max_abs"] = float(np.abs(np.clip(state_vector[GRIPPERS], 0, 1) - grip[7]).max())

    stage = current.get("stage_observation")
    identity, object_row = _object(stage)
    position = _position(object_row)
    if position is None:
        return out
    hands = {side: _tcp(stage, side) for side in ("left", "right")}
    hands = {side: tcp for side, tcp in hands.items() if tcp is not None}
    if not hands:
        return out
    side = min(hands, key=lambda key: np.linalg.norm(hands[key] - position))
    relative = hands[side] - position
    distance = float(np.linalg.norm(relative))
    out["nearest_hand_object_distance_m"] = distance
    out["nearest_hand_object_xy_distance_m"] = float(np.linalg.norm(relative[:2]))
    out["nearest_hand_height_over_object_m"] = float(relative[2])
    object_rotation = rotation_wxyz(object_row.get("pose", {}).get("q"))
    tcp_rotation = rotation_wxyz(stage["robot"][side]["tcp_world_pose"][3:7])
    if object_rotation is not None:
        local_position = object_rotation.T @ relative
        for axis, value in zip("xyz", local_position):
            out[f"object_local_tcp_{axis}_m"] = float(value)
        if tcp_rotation is not None:
            relative_rotation = object_rotation.T @ tcp_rotation
            # Two orthonormal TCP axes fully specify relative orientation;
            # world rotation and quaternion sign do not change these features.
            for tcp_axis, column in (("x", 0), ("z", 2)):
                for object_axis, value in zip("xyz", relative_rotation[:, column]):
                    out[f"tcp_{tcp_axis}_axis_in_object_{object_axis}"] = float(np.clip(value, -1, 1))
    roles = _contacts(stage, object_row)
    if roles is not None:
        out["hand_contact_candidate"] = float(side + "_gripper" in roles)
        out["table_contact_candidate"] = float("table" in roles)

    initial_identity, initial_object = _object(plans[0].get("stage_observation"))
    initial_position = _position(initial_object)
    if initial_identity == identity and initial_position is not None:
        out["object_height_from_start_m"] = float(position[2] - initial_position[2])
    if old is not None:
        grip_index = 6 if side == "left" else 13
        arm = ARMS[0 if side == "left" else 1]
        out["nearest_hand_prior_future_gripper_min"] = float(np.clip(old[8:16, grip_index], 0, 1).min())
        out["nearest_hand_prior_future_joint_motion_rad"] = _rms(old[8:16, arm] - old[7, arm])

    if previous is not None:
        prev_stage = previous.get("stage_observation")
        prev_identity, prev_object = _object(prev_stage)
        prev_position = _position(prev_object)
        prev_tcp = _tcp(prev_stage, side)
        if prev_identity == identity and prev_position is not None and prev_tcp is not None:
            old_relative = prev_tcp - prev_position
            displacement = relative - old_relative
            length = float(np.linalg.norm(displacement))
            out["object_step_motion_m"] = float(np.linalg.norm(position - prev_position))
            progress = float(np.linalg.norm(old_relative) - distance)
            out["approach_progress_m"] = progress
            out["relative_motion_m"] = length
            if distance > 1e-12:
                toward = -relative / distance
                radial = float(displacement @ toward)
                out["lateral_motion_m"] = float(np.linalg.norm(displacement - radial * toward))
                out["radial_closing_fraction"] = radial / distance
                if length > 1e-12:
                    out["approach_cosine"] = float(np.clip(radial / length, -1, 1))
            tau = float(np.clip(-(relative @ displacement) / (length * length), 0, 1)) if length > 1e-12 else 0.0
            out["linear_forecast_closest_distance_m"] = float(np.linalg.norm(relative + tau * displacement))
            prev_roles = _contacts(prev_stage, prev_object)
            if roles is not None and prev_roles is not None:
                out["hand_contact_candidate_onset"] = float(side + "_gripper" in roles and side + "_gripper" not in prev_roles)
    assert all(value is None or np.isfinite(value) for value in out.values())
    return out
