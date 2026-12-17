"""Native manipulands, physical target identities and placement references for stage SR.

Target geometry may be a physical actor's origin, one of its named functional
points, or a world-space reference computed by the native task. A world-only
reference has no contact identity.
"""
import math

TASK_ACTORS = {
    "adjust_bottle": ("bottle", None),
    "handover_block": ("box", "target_box"),
    "handover_mic": ("microphone", None),
    "hanging_mug": ("mug", "rack"),
    "move_can_pot": ("can", None),
    "move_pillbottle_pad": ("pillbottle", "pad"),
    "move_stapler_pad": ("stapler", "pad"),
    "place_a2b_left": ("object", "target_object"),
    "place_a2b_right": ("object", "target_object"),
    "place_bread_skillet": ("bread", "skillet"),
    "place_container_plate": ("container", "plate"),
    "place_empty_cup": ("cup", "coaster"),
    "place_fan": ("fan", "pad"),
    "place_mouse_pad": ("mouse", "target"),
    "place_object_scale": ("object", "scale"),
    "place_object_stand": ("object", "displaystand"),
    "place_phone_stand": ("phone", "stand"),
    "place_shoe": ("shoe", "target_block"),
    "rotate_qrcode": ("qrcode", None),
    "stamp_seal": ("seal", "target"),
}
SUPPORTED_TASKS = tuple(sorted(TASK_ACTORS))
_FUNCTIONAL_TARGET = {
    "place_bread_skillet", "place_empty_cup", "place_object_scale",
    "place_object_stand", "place_phone_stand",
}
_WORLD_REFERENCE = {
    "handover_mic": "handover_middle_pose",
    "move_can_pot": "target_pose",
    "place_fan": "target_pose",
    "rotate_qrcode": "target_pose",
}
_SIDE_OFFSET = {"place_a2b_left": -0.13, "place_a2b_right": 0.13}


def target_name(task, target_actor):
    if target_actor is None:
        if task == "adjust_bottle":
            return "native_bottle_hold_pose"
        return _WORLD_REFERENCE[task]
    body = getattr(target_actor, "actor", target_actor)
    entity = getattr(body, "entity", body)
    return str(entity.get_name() if hasattr(entity, "get_name") else getattr(entity, "name", "unnamed"))


def resolve_target_pose(task, env, target_actor):
    """Get the physical reference without executing, simulating, or scoring an action."""
    if (target_actor is None) != (TASK_ACTORS[task][1] is None):
        raise ValueError(f"Missing or unexpected contact target for {task}")
    if task == "adjust_bottle":
        value = env.right_target_pose if env.qpose_tag == 1 else env.left_target_pose
    elif task in _WORLD_REFERENCE:
        value = getattr(env, _WORLD_REFERENCE[task])
    elif task in _FUNCTIONAL_TARGET:
        value = target_actor.get_functional_point(0, "pose")
    else:
        value = target_actor.get_pose() if hasattr(target_actor, "get_pose") else target_actor.pose
    if hasattr(value, "p") and hasattr(value, "q"):
        position, quaternion = value.p, value.q
    else:
        if len(value) != 7:
            raise ValueError(f"Invalid world pose for {task}")
        position, quaternion = value[:3], value[3:]
    p = [float(v) for v in position]
    q = [float(v) for v in quaternion]
    if len(p) != 3 or len(q) != 4 or not all(math.isfinite(v) for v in p + q):
        raise ValueError(f"Nonfinite or invalid target pose for {task}")
    if task in _SIDE_OFFSET:
        # Native play_once places A to the left/right of B in world coordinates.
        p[0] += _SIDE_OFFSET[task]
    return {"p": p, "q": q}
