"""Read current RoboTwin geometry/contact state without advancing simulation.

This privileged pilot observes physics, not skill truth. No success predicate,
image acquisition, expert program, scene proxy, or action is called here.
"""
import math


from .stage_tasks import TASK_ACTORS, resolve_target_pose, target_name


def entity_of(value):
    if hasattr(value, "actor"):
        value = value.actor
    return getattr(value, "entity", value)


def entity_id(value):
    value = entity_of(value)
    if hasattr(value, "get_per_scene_id"):
        return int(value.get_per_scene_id())
    if hasattr(value, "per_scene_id"):
        return int(value.per_scene_id)
    # This path supports plain CPU test doubles, not SAPIEN runtime entities.
    return id(value)


def name_of(value):
    return str(value.get_name() if hasattr(value, "get_name") else getattr(value, "name", "unnamed"))


def vector(value, length=None):
    result = [float(x) for x in value]
    if length is not None and len(result) != length:
        raise ValueError(("Unexpected physical vector length", len(result), length))
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Nonfinite physical state")
    return result


def pose_of(value):
    pose = value.get_pose() if hasattr(value, "get_pose") else value.pose
    return {"p": vector(pose.p, 3), "q": vector(pose.q, 4)}


class StageObserver:
    def __init__(self, task_name):
        if task_name not in TASK_ACTORS:
            raise ValueError(("Unsupported stage-observer task", task_name))
        self.task_name = task_name
        self.reset()

    def reset(self):
        self.observations = 0

    def observe(self, env):
        """Read one current state. API/schema failures deliberately propagate.

        Call once before each plan, including plan 0. Contacts with no contact
        points are ignored. Role lookup uses SAPIEN body.entity IDs, exactly as
        in the earlier telemetry; a robot arm link is not a gripper contact.
        """
        object_attr, target_attr = TASK_ACTORS[self.task_name]
        obj = getattr(env, object_attr)
        target = getattr(env, target_attr) if target_attr is not None else None
        role_map = {}

        def register(value, roles):
            entity = entity_of(value)
            key = entity_id(entity)
            entry = role_map.setdefault(key, {
                "entity_id": key, "name": name_of(entity), "roles": set(),
            })
            entry["roles"].update(roles)

        register(obj, ["object"])
        if target is not None:
            register(target, ["target"])
        register(env.table, ["table"])
        robot_states = {}
        for side in ("left", "right"):
            robot = env.robot
            articulation = getattr(robot, side + "_entity")
            links = articulation.get_links()
            gripper_joints = getattr(robot, side + "_gripper")
            gripper_ids = {entity_id(joint.child_link) for joint, *_ in gripper_joints}
            names = getattr(robot, side + "_fix_gripper_name", [])
            names = {names} if isinstance(names, str) else set(names)
            gripper_link_count = 0
            for link in links:
                roles = [side + "_robot"]
                if entity_id(link) in gripper_ids or name_of(link) in names:
                    roles.append(side + "_gripper")
                    gripper_link_count += 1
                register(link, roles)
            if not gripper_link_count:
                raise ValueError(("No gripper links identified", side))
            active = list(articulation.get_active_joints())
            qpos = vector(articulation.get_qpos())
            if len(qpos) != len(active):
                raise ValueError("Stage observer requires one DOF per active joint")
            measured = []
            for joint, *_ in gripper_joints:
                index = active.index(joint) if joint in active else None
                measured.append({"joint": name_of(joint), "active_index": index,
                                 "actual_qpos": qpos[index] if index is not None else None,
                                 "observed": index is not None})
            command = float(getattr(robot, "get_" + side + "_gripper_val")())
            if not math.isfinite(command):
                raise ValueError("Nonfinite gripper command")
            robot_states[side] = {
                "tcp_world_pose": vector(getattr(robot, "get_" + side + "_tcp_pose")(), 7),
                "gripper_command": command,
                "gripper_actual_joints": measured,
            }
        # Needed for explicit ground contact; other environment bodies remain
        # marked environment rather than being silently treated as a hand.
        for actor in env.scene.get_all_actors():
            register(actor, ["ground"] if name_of(actor) == "ground" else [])
        contacts = env.scene.get_contacts()
        partners = {}
        object_pairs = 0
        for contact in contacts:
            if not contact.points:
                continue
            bodies = list(contact.bodies)
            if len(bodies) != 2:
                raise ValueError("Expected two contact bodies")
            ids = [entity_id(body.entity) for body in bodies]
            object_key = entity_id(obj)
            if object_key not in ids:
                continue
            other_index = 1 - ids.index(object_key)
            other = bodies[other_index].entity
            other_key = ids[other_index]
            if other_key not in role_map:
                register(other, [])
            descriptor = role_map[other_key]
            partners[other_key] = {"name": descriptor["name"], "roles": sorted(descriptor["roles"])}
            object_pairs += 1
        partner_rows = sorted(partners.values(), key=lambda p: (p["name"], tuple(p["roles"])))
        roles = sorted({role for p in partner_rows for role in p["roles"]})
        result = {
            "schema_version": 1, "task": self.task_name, "valid": True,
            "object": {"name": name_of(entity_of(obj)), "pose": pose_of(obj)},
            "target": {"name": target_name(self.task_name, target), "pose": resolve_target_pose(self.task_name, env, target)},
            "robot": robot_states, "object_contact_roles": roles,
            "object_contact_partners": partner_rows,
            "contact_observation": {"complete": True, "contacts_checked": len(contacts),
                                    "object_contact_pairs": object_pairs},
            "units": {"position": "m", "quaternion": "wxyz", "actual_joint_position": "native joint units"},
            "contact_is_stable_grasp_or_support_label": False,
        }
        self.observations += 1
        return result
