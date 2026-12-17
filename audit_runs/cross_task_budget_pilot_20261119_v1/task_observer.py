"""Read-only physics diagnostics for the cross-task budget pilot.

Call once at each pre-plan boundary, including plan 0, and reset between scene
rebuilds. This module imports neither SAPIEN nor torch. It never advances physics,
acquires images, invokes an expert/success predicate, or produces skill labels.
The first observation is a baseline, not an inferred object creation timestamp.
Entity identifiers are used only for in-memory joins and never serialized.
"""
from copy import deepcopy
import json
import math


TASK_OBJECTS = {
    "stamp_seal": ("seal", "target"),
    "turn_switch": ("switch",),
    "press_stapler": ("stapler",),
    "move_playingcard_away": ("playingcards",),
}


def unknown(reason):
    return {"status": "unknown", "reason": reason}


def read(reader, reason):
    """Represent absent/unsupported reads explicitly, without unstable reprs."""
    try:
        return reader()
    except (AttributeError, TypeError, ValueError, RuntimeError, IndexError) as exc:
        return unknown(reason + ":" + type(exc).__name__)


def is_unknown(value):
    return isinstance(value, dict) and value.get("status") == "unknown"


def actor_of(value):
    return getattr(value, "actor", value)


def entity_of(value):
    return getattr(actor_of(value), "entity", actor_of(value))


def identity(value):
    """SAPIEN contact bodies refer to entities; this key must stay private."""
    entity = entity_of(value)
    if hasattr(entity, "get_per_scene_id"):
        return ("scene", int(entity.get_per_scene_id()))
    if hasattr(entity, "per_scene_id"):
        return ("scene", int(entity.per_scene_id))
    return ("python", id(entity))  # CPU doubles and not-yet-added entities.


def name_of(value):
    value = actor_of(value)
    name = value.get_name() if hasattr(value, "get_name") else getattr(value, "name", None)
    if name is None and hasattr(value, "entity"):
        return name_of(value.entity)
    return name if isinstance(name, str) and name else "unknown"


def vector(value, length=None, allow_infinite=False):
    result = []
    for entry in value:
        number = float(entry)
        if math.isnan(number) or (not allow_infinite and not math.isfinite(number)):
            raise ValueError("nonfinite physical measurement")
        if number == 0:
            number = 0.0  # Signed zero must not change reconstruction hashes.
        result.append(number if math.isfinite(number) else ("inf" if number > 0 else "-inf"))
    if length is not None and len(result) != length:
        raise ValueError("unexpected physical vector length")
    return result


def pose_of(value):
    value = actor_of(value)
    # PhysxArticulation.get_root_pose is explicit. RoboTwin also uses get_pose
    # on this same object; the fallback supports that native alias and Entity.
    if hasattr(value, "get_root_pose"):
        pose = value.get_root_pose()
    elif hasattr(value, "get_pose"):
        pose = value.get_pose()
    else:
        pose = value.pose
    return {"p": vector(pose.p, 3), "q": vector(pose.q, 4)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def child_of(joint):
    if hasattr(joint, "get_child_link"):
        return joint.get_child_link()
    return joint.child_link


def joint_layout(articulation):
    """Map qpos using DOF widths, never treating a multi-DOF joint as scalar."""
    joints = list(articulation.get_active_joints())
    qpos = vector(articulation.get_qpos())
    widths = []
    for joint in joints:
        if hasattr(joint, "get_dof"):
            width = int(joint.get_dof())
        elif hasattr(joint, "dof"):
            width = int(joint.dof)
        elif len(qpos) == len(joints):
            # Every active joint has at least one DOF, so this is unambiguous.
            width = 1
        else:
            raise ValueError("active joint DOF unavailable")
        if width < 1:
            raise ValueError("active joint has no DOFs")
        widths.append(width)
    if sum(widths) != len(qpos):
        raise ValueError("joint DOFs do not match qpos")
    offset, rows = 0, []
    for joint, width in zip(joints, widths):
        rows.append({"joint": name_of(joint), "active_indices": list(range(offset, offset + width)),
                     "actual_qpos": qpos[offset] if width == 1 else qpos[offset:offset + width],
                     "status": "observed"})
        offset += width
    return joints, rows


def articulation_state(value):
    actor = actor_of(value)
    if actor is None:
        return unknown("object_missing")
    if not hasattr(actor, "get_links"):
        return {"status": "not_applicable"}
    links = read(lambda: list(actor.get_links()), "articulation_links_unavailable")
    layout = read(lambda: joint_layout(actor), "articulation_joint_mapping_unavailable")
    return {
        "status": "observed",
        "qpos": read(lambda: vector(actor.get_qpos()), "articulation_qpos_unavailable"),
        "qlimits": read(lambda: [vector(row, 2, allow_infinite=True) for row in actor.get_qlimits()],
                        "articulation_qlimits_unavailable"),
        "active_joints": layout if is_unknown(layout) else layout[1],
        "link_poses": links if is_unknown(links) else sorted(
            [{"name": name_of(link), "pose": read(lambda link=link: pose_of(link), "link_pose_unavailable")}
             for link in links], key=canonical),
    }


class TaskObserver:
    def __init__(self, task):
        if task not in TASK_OBJECTS:
            raise ValueError("unsupported task observer task: " + str(task))
        self.task = task
        self.reset()

    def reset(self):
        self.observations = 0
        self.initial_objects = None

    def observe(self, env):
        roles = {}

        def register(value, role_names=(), sources=()):
            if value is None:
                return
            key = identity(value)
            entry = roles.setdefault(key, {"name": name_of(entity_of(value)), "roles": set(), "sources": set()})
            entry["roles"].update(role_names)
            entry["sources"].update(sources)

        def descriptor(value):
            register(value)
            entry = roles[identity(value)]
            return {"name": entry["name"], "roles": sorted(entry["roles"] or {"unknown"}),
                    "sources": sorted(entry["sources"])}

        objects = {}
        object_membership_complete = True
        for attr in TASK_OBJECTS[self.task]:
            obj = getattr(env, attr, None)
            actor = actor_of(obj)
            state = {"attr": attr, "name": name_of(obj),
                     "pose": read(lambda: pose_of(obj), "object_pose_unavailable"),
                     "articulation": articulation_state(obj)}
            objects[attr] = state
            if obj is None:
                object_membership_complete = False
            elif hasattr(actor, "get_links"):
                links = read(lambda: list(actor.get_links()), "object_contact_links_unavailable")
                if is_unknown(links) or not links:
                    object_membership_complete = False
                else:
                    for link in links:
                        register(link, ["object:" + attr], ["objects." + attr + ".links." + name_of(link)])
            else:
                register(obj, ["object:" + attr], ["objects." + attr])

        register(getattr(env, "table", None), ["table"], ["env.table"])
        register(getattr(env, "ground", None), ["ground"], ["env.ground"])
        robot = getattr(env, "robot", None)
        shared = (getattr(robot, "left_entity", None) is getattr(robot, "right_entity", None))
        robot_states = {}
        robot_membership_complete = True
        for side in ("left", "right"):
            articulation = actor_of(getattr(robot, side + "_entity", None))
            links = read(lambda: list(articulation.get_links()), "robot_links_unavailable")
            gripper = getattr(robot, side + "_gripper", None)
            gripper_joints = [] if gripper is None else [item[0] for item in gripper if item and item[0] is not None]
            gripper_ids = set()
            for joint in gripper_joints:
                child = read(lambda: child_of(joint), "gripper_child_unavailable")
                if not is_unknown(child) and child is not None:
                    gripper_ids.add(identity(child))
            fixed = getattr(robot, side + "_fix_gripper_name", []) or []
            fixed = {fixed} if isinstance(fixed, str) else set(fixed)
            arm_ids = set()
            for joint in getattr(robot, side + "_arm_joints", []) or []:
                child = read(lambda: child_of(joint), "arm_child_unavailable")
                if not is_unknown(child) and child is not None:
                    arm_ids.add(identity(child))
            identified_gripper_links = []
            if not is_unknown(links):
                for link in links:
                    link_roles = ["robot"]
                    is_gripper = identity(link) in gripper_ids or name_of(link) in fixed
                    if not shared or identity(link) in arm_ids or is_gripper:
                        link_roles.append(side + "_robot")
                    if is_gripper:
                        link_roles.append(side + "_gripper")
                        identified_gripper_links.append(name_of(link))
                    source = "robot.shared" if shared else "robot." + side
                    register(link, link_roles, [source + ".links." + name_of(link)])
            if is_unknown(links) or not identified_gripper_links or gripper is None:
                robot_membership_complete = False
            layout = read(lambda: joint_layout(articulation), "gripper_joint_mapping_unavailable")
            measured = []
            for joint in gripper_joints:
                if not is_unknown(layout) and joint in layout[0]:
                    measured.append(deepcopy(layout[1][layout[0].index(joint)]))
                else:
                    measured.append({"joint": name_of(joint), "active_indices": None,
                                     "actual_qpos": unknown("joint_not_mapped_to_qpos"), "status": "unknown"})
            robot_states[side] = {
                "tcp_world_pose": read(lambda: vector(getattr(robot, "get_" + side + "_tcp_pose")(), 7),
                                       "tcp_pose_unavailable"),
                "gripper_command": read(lambda: vector([getattr(robot, "get_" + side + "_gripper_val")()], 1)[0],
                                        "gripper_command_unavailable"),
                "gripper_actual_joints": measured if gripper is not None else unknown("gripper_joints_unavailable"),
                "gripper_membership": {"status": "observed", "links": sorted(identified_gripper_links)}
                if identified_gripper_links else unknown("no_gripper_links_identified"),
                "robot_link_membership": "unknown" if is_unknown(links) else "observed",
            }

        scene = getattr(env, "scene", None)
        actors = read(lambda: list(scene.get_all_actors()), "scene_actors_unavailable")
        if not is_unknown(actors):
            for actor in actors:
                # RoboTwin's named ground is created by scene.add_ground.
                if name_of(actor) == "ground":
                    register(actor, ["ground"], ["scene.ground"])
        raw_contacts = read(lambda: list(scene.get_contacts()), "contacts_unavailable")
        contacts, errors = [], []
        partners = {attr: {} for attr in objects}
        for contact in [] if is_unknown(raw_contacts) else raw_contacts:
            points = read(lambda: list(contact.points), "contact_points_unavailable")
            if is_unknown(points):
                errors.append(points)
                continue
            if not points:
                continue
            bodies = read(lambda: list(contact.bodies), "contact_bodies_unavailable")
            if is_unknown(bodies) or len(bodies) != 2:
                errors.append(unknown("contact_requires_two_bodies"))
                continue
            endpoints = [descriptor(body) for body in bodies]
            involved = {role[7:] for endpoint in endpoints for role in endpoint["roles"] if role.startswith("object:")}
            if not involved:
                continue
            for index, endpoint in enumerate(endpoints):
                for role in endpoint["roles"]:
                    if role.startswith("object:"):
                        partner = endpoints[1 - index]
                        partners[role[7:]][canonical(partner)] = partner
            # Normals/impulses depend on body ordering. Preserve their explicit
            # body order, then normalize the sign if canonical ordering swaps it.
            flipped = canonical(endpoints[0]) > canonical(endpoints[1])
            point_rows = []
            for point in points:
                row = {"position": read(lambda: vector(point.position, 3), "contact_position_unavailable"),
                       "separation": read(lambda: vector([point.separation], 1)[0], "contact_separation_unavailable")}
                for field in ("normal", "impulse"):
                    value = read(lambda field=field: vector(getattr(point, field), 3), "contact_" + field + "_unavailable")
                    row[field] = vector([-x for x in value]) if flipped and not is_unknown(value) else value
                point_rows.append(row)
            contacts.append({"endpoints": sorted(endpoints, key=canonical),
                             "points": sorted(point_rows, key=canonical), "point_count": len(points)})
        complete = (not is_unknown(raw_contacts) and not errors and object_membership_complete
                    and robot_membership_complete)
        for attr, state in objects.items():
            rows = sorted(partners[attr].values(), key=canonical)
            state["contact_partners"] = rows
            state["contact_roles"] = sorted({role for row in rows for role in row["roles"]} | ({"unknown"} if not complete else set()))
            state["contact_status"] = "observed" if complete else "unknown"
        if self.initial_objects is None:
            self.initial_objects = deepcopy({attr: {key: state[key] for key in ("attr", "name", "pose", "articulation")}
                                             for attr, state in objects.items()})
        result = {
            "schema_version": 1, "task": self.task, "objects": objects,
            "initial_objects": deepcopy(self.initial_objects),
            "initial_objects_source": "first_observe_after_reset",
            "robot": robot_states, "contacts": sorted(contacts, key=canonical),
            "contact_observation": {"complete": complete, "status": "observed" if complete else "unknown",
                                    "object_membership_complete": object_membership_complete,
                                    "robot_membership_complete": robot_membership_complete,
                                    "contacts_checked": None if is_unknown(raw_contacts) else len(raw_contacts),
                                    "object_contact_pairs": len(contacts), "errors": sorted(errors, key=canonical),
                                    "source": raw_contacts if is_unknown(raw_contacts) else "scene.get_contacts"},
            "units": {"position": "m", "quaternion": "wxyz", "joint_position": "native joint units",
                      "infinite_joint_limit_encoding": ["-inf", "inf"]},
            "contact_is_stable_grasp_or_support_label": False,
        }
        canonical(result)  # Reject non-JSON/nonfinite leakage at the boundary.
        self.observations += 1
        return result
