"""CPU-only source-trajectory diagnostics; never imports a simulator or torch.

Writes FAILURE_DIAGNOSIS.json in this new audit root. It does not edit source runs.
All reported plan numbers are one-based observations BEFORE that plan's action.
"""

import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "cross_task_budget_pilot_20261119_v1"
ROBOTWIN = SOURCE / "robotwin_root"


def read_json(path):
    return json.loads(path.read_text())


def provenance(path):
    return {
        "path": str(path),
        "resolved_path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def world_point(pose, matrix, scale):
    """Actor.get_point: world T @ local T, after scaling local translation.

    SAPIEN quaternion order is wxyz. Normalized quaternion rotation is expanded
    here to avoid importing SAPIEN, numpy, torch, or GPU/runtime dependencies.
    """
    w, x, y, z = pose["q"]
    s = 2.0 / (w*w + x*x + y*y + z*z)
    rotation = [
        [1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w)],
        [s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w)],
        [s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)],
    ]
    scales = scale if isinstance(scale, list) else [scale]*3
    local = [matrix[i][3] * scales[i] for i in range(3)]
    return [pose["p"][i] + sum(rotation[i][j]*local[j] for j in range(3))
            for i in range(3)]


def contact_points(row):
    return [point for contact in row["stage_observation"]["contacts"]
            for point in contact["points"]]


def loaded(point):
    # Diagnostic tolerance, not part of either task's native success predicate.
    return math.sqrt(sum(x*x for x in point["impulse"])) > 1e-6


def summarize_episode(task, case_id):
    path = SOURCE / f"runs/{task}/search/episodes/{case_id:04d}.json"
    episode = read_json(path)
    rows = episode["plans"]
    return {
        "source": provenance(path),
        "case_id": case_id,
        "scene_id": episode["canonical_scene_id"],
        "seed": episode["scene_seed"],
        "arm": episode["case"]["arm"],
        "success": episode["success"],
        "steps": episode["steps"],
        "replans": episode["replans"],
        "first_recorded_contact_candidate_plan_number1": next(
            (r["plan_index"]+1 for r in rows if contact_points(r)), None),
        "first_recorded_nonzero_impulse_plan_number1": next(
            (r["plan_index"]+1 for r in rows if any(loaded(p) for p in contact_points(r))), None),
    }, rows


def plan_sample(row, side):
    points = contact_points(row)
    robot = row["stage_observation"]["robot"][side]
    return {
        "plan_number1": row["plan_index"]+1,
        "tcp_world_xyz_m": robot["tcp_world_pose"][:3],
        "gripper_command": robot["gripper_command"],
        "candidate_point_count": len(points),
        "loaded_point_count": sum(loaded(p) for p in points),
        "minimum_separation_m": min((p["separation"] for p in points), default=None),
        "sum_point_impulse_norms": sum(math.sqrt(sum(x*x for x in p["impulse"])) for p in points),
    }


def main():
    output = {
        "scope": "Retrospective development diagnostics of two selected source97 failures; not evidence of online signal validity or generalization.",
        "plan_numbering": "1-based; sampled before the named plan, after preceding plan's executed actions",
        "impulse_diagnostic_threshold": "point impulse Euclidean norm > 1e-6; not a native success condition",
        "sources": [provenance(ROBOTWIN / path) for path in (
            "envs/turn_switch.py", "envs/press_stapler.py",
            "envs/utils/actor_utils.py", "envs/utils/create_actor.py", "envs/_base_task.py")],
        "tasks": {},
    }
    for task, low_id, high_id, side in (
        ("turn_switch", 0, 1, "right"), ("press_stapler", 2, 3, "left")
    ):
        low, rows = summarize_episode(task, low_id)
        high, _ = summarize_episode(task, high_id)
        task_result = {"source97": low, "source165": high}
        if task == "press_stapler":
            asset_path = ROBOTWIN / "assets/objects/048_stapler/model_data1.json"
            asset = read_json(asset_path)
            pose = rows[0]["stage_observation"]["objects"]["stapler"]["pose"]
            target = world_point(pose, asset["contact_points_pose"][2], asset["scale"])
            task_result.update({
                "asset": provenance(asset_path), "actor_pose": pose,
                "contact_point_index": 2, "target_xyz_m": target,
                "native_position_rule": "abs(dx)<0.03 AND abs(dy)<0.03 AND abs(dz)<0.03; strict component-wise box, not Euclidean distance",
            })
            samples = []
            for n in (8, 9, 10, 11, 12, 15, 20, 50):
                row = rows[n-1]
                sample = plan_sample(row, side)
                points = contact_points(row)
                if points:
                    best = min(points, key=lambda p: max(abs(p["position"][i]-target[i]) for i in range(3)))
                    delta = [best["position"][i]-target[i] for i in range(3)]
                    sample.update({"best_componentwise_contact_position_m": best["position"],
                                   "best_componentwise_contact_delta_m": delta,
                                   "any_recorded_contact_inside_native_box": any(
                                       all(abs(p["position"][i]-target[i]) < 0.03 for i in range(3)) for p in points)})
                samples.append(sample)
            task_result["samples"] = samples
            task_result["all_recorded_plans_any_contact_inside_native_box"] = any(
                all(abs(p["position"][i]-target[i]) < 0.03 for i in range(3))
                for row in rows for p in contact_points(row))
        else:
            asset_path = ROBOTWIN / "assets/objects/056_switch/100880/model_data.json"
            asset = read_json(asset_path)
            point = asset["contact_points"][0]
            obj = rows[0]["stage_observation"]["objects"]["switch"]
            pose = next(link["pose"] for link in obj["articulation"]["link_poses"] if link["name"] == point["base"])
            target = world_point(pose, point["matrix"], asset["scale"])
            task_result.update({
                "asset": provenance(asset_path), "expert_contact_reference_xyz_m": target,
                "reference_only": "Expert annotation, not native success target; native success uses joint qpos only",
                "native_qpos_threshold": obj["articulation"]["qlimits"][0][1] - 0.05,
            })
            samples = []
            for n in (4, 5, 6, 7, 8, 12, 20, 50):
                row = rows[n-1]
                sample = plan_sample(row, side)
                sample["qpos"] = row["stage_observation"]["objects"]["switch"]["articulation"]["qpos"]
                samples.append(sample)
            task_result["samples"] = samples
        output["tasks"][task] = task_result
    target_path = ROOT / "FAILURE_DIAGNOSIS.json"
    target_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(target_path)


if __name__ == "__main__":
    main()
