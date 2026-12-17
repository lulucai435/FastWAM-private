"""CPU tests: no SAPIEN renderer, simulation stepping, CUDA, or model imports."""
import json
import unittest
from types import SimpleNamespace

from task_observer import TASK_OBJECTS, TaskObserver


class Entity:
    serial = 90000

    def __init__(self, name, p=(0.0, 0.0, 0.8)):
        Entity.serial += 1
        self.per_scene_id = Entity.serial
        self.name = name
        self.pose = SimpleNamespace(p=list(p), q=[1.0, 0.0, 0.0, 0.0])

    def get_name(self):
        return self.name

    def get_pose(self):
        return self.pose


class Link:
    """SAPIEN 3 articulation links are components with an Entity."""

    def __init__(self, name):
        self.entity = Entity(name)

    def get_name(self):
        return self.entity.get_name()

    def get_pose(self):
        return self.entity.get_pose()


class Joint:
    def __init__(self, name, child, dof=1):
        self.name, self.child_link, self.dof = name, child, dof

    def get_name(self):
        return self.name


class Articulation:
    def __init__(self, name, links, joints, qpos, limits=None):
        self.name, self.links, self.joints, self.qpos = name, links, joints, list(qpos)
        self.limits = limits or [[-1.0, 1.0] for _ in qpos]
        self.root_pose = SimpleNamespace(p=[0.12, 0.03, 0.84], q=[1.0, 0.0, 0.0, 0.0])

    def get_name(self):
        return self.name

    def get_links(self):
        return self.links

    def get_active_joints(self):
        return self.joints

    def get_qpos(self):
        return self.qpos

    def get_qlimits(self):
        return self.limits

    def get_root_pose(self):
        return self.root_pose


class Actor:
    """Minimal RoboTwin wrapper: the native actor may be an articulation."""

    def __init__(self, actor):
        self.actor = actor


class Contact:
    def __init__(self, a, b, point_count=1, reverse=False):
        entities = [getattr(a, "entity", a), getattr(b, "entity", b)]
        if reverse:
            entities.reverse()
        self.bodies = [SimpleNamespace(entity=entity) for entity in entities]
        sign = -1 if reverse else 1
        self.points = [SimpleNamespace(position=[0.1 + i * 0.01, 0.2, 0.8],
                                       normal=[0.0, 0.0, float(sign)],
                                       impulse=[0.0, 0.0, 0.01 * sign], separation=-0.0001)
                       for i in range(point_count)]


def forbidden(*args, **kwargs):
    raise AssertionError("observer called a forbidden state-changing or label API")


def fixture(task="stamp_seal", shared=False):
    env = SimpleNamespace(check_success=forbidden, play_once=forbidden, get_obs=forbidden,
                          step=forbidden, take_action=forbidden, expert=forbidden)
    env.table = Entity("table")
    ground = Entity("ground", (0, 0, 0))
    for attr in TASK_OBJECTS[task]:
        setattr(env, attr, Actor(Entity("model_" + attr)))
    if task == "stamp_seal":
        env.target = Entity("box")  # create_visual_box returns a bare Entity.
    if task == "turn_switch":
        base, toggle = Link("switch_base"), Link("switch_toggle")
        joint = Joint("switch_hinge", toggle)
        env.switch = Actor(Articulation("056_switch", [base, toggle], [joint], [0.15], [[0.0, 0.8]]))
    robot = SimpleNamespace()
    for side in ("left", "right"):
        arm, palm, finger = Link(side + "_forearm"), Link(side + "_palm"), Link(side + "_finger")
        arm_joint, grip_joint = Joint(side + "_arm_joint", arm), Joint(side + "_finger_joint", finger)
        articulation = Articulation(side + "_robot", [arm, palm, finger], [arm_joint, grip_joint], [0.5, 0.022])
        setattr(robot, side + "_entity", articulation)
        setattr(robot, side + "_arm_joints", [arm_joint])
        setattr(robot, side + "_gripper", [(grip_joint, 1.0, 0.0)])
        setattr(robot, side + "_fix_gripper_name", [side + "_palm"])
        setattr(robot, "get_" + side + "_tcp_pose", lambda: [0.1, 0.2, 0.9, 1, 0, 0, 0])
        setattr(robot, "get_" + side + "_gripper_val", lambda: 0.75)
    if shared:
        left, right = robot.left_entity, robot.right_entity
        shared_articulation = Articulation("dual_robot", left.links + right.links + [Link("shared_base")],
                                          left.joints + right.joints, left.qpos + right.qpos)
        robot.left_entity = robot.right_entity = shared_articulation
    env.robot = robot
    env.contacts = []
    env.scene = SimpleNamespace(get_contacts=lambda: env.contacts,
                                get_all_actors=lambda: [ground, env.table], step=forbidden)
    return env


class TaskObserverTests(unittest.TestCase):
    def test_supported_task_mapping_and_visual_entity(self):
        for task, attrs in TASK_OBJECTS.items():
            with self.subTest(task=task):
                snapshot = TaskObserver(task).observe(fixture(task))
                self.assertEqual(tuple(snapshot["objects"]), attrs)
                self.assertTrue(snapshot["contact_observation"]["complete"])
                json.dumps(snapshot, allow_nan=False)
        snapshot = TaskObserver("stamp_seal").observe(fixture())
        self.assertEqual(snapshot["objects"]["target"]["name"], "box")
        self.assertEqual(snapshot["objects"]["target"]["contact_roles"], [])
        self.assertFalse(snapshot["contact_is_stable_grasp_or_support_label"])

    def test_robot_forearm_contact_is_not_gripper_contact(self):
        env = fixture()
        env.contacts = [Contact(env.seal.actor, env.robot.left_entity.links[0])]
        snapshot = TaskObserver("stamp_seal").observe(env)
        self.assertEqual(snapshot["objects"]["seal"]["contact_roles"], ["left_robot", "robot"])
        self.assertNotIn("left_gripper", snapshot["objects"]["seal"]["contact_roles"])
        state = snapshot["robot"]["left"]
        self.assertEqual(state["gripper_command"], 0.75)
        self.assertEqual(state["gripper_actual_joints"][0]["actual_qpos"], 0.022)
        self.assertEqual(state["gripper_actual_joints"][0]["active_indices"], [1])

    def test_finger_and_configured_fixed_palm_are_grippers(self):
        for link in (1, 2):
            env = fixture()
            env.contacts = [Contact(env.seal.actor, env.robot.right_entity.links[link])]
            snapshot = TaskObserver("stamp_seal").observe(env)
            self.assertEqual(snapshot["objects"]["seal"]["contact_roles"], ["right_gripper", "right_robot", "robot"])

    def test_articulation_link_contacts_and_actual_root_state(self):
        env = fixture("turn_switch")
        toggle = env.switch.actor.links[1]
        env.contacts = [Contact(toggle, env.robot.left_entity.links[2], point_count=2),
                        Contact(env.switch.actor.links[0], env.table)]
        snapshot = TaskObserver("turn_switch").observe(env)
        obj = snapshot["objects"]["switch"]
        self.assertEqual(obj["pose"]["p"], [0.12, 0.03, 0.84])
        self.assertEqual(obj["articulation"]["qpos"], [0.15])
        self.assertEqual(obj["articulation"]["qlimits"], [[0.0, 0.8]])
        self.assertEqual(len(obj["articulation"]["link_poses"]), 2)
        self.assertEqual(obj["contact_roles"], ["left_gripper", "left_robot", "robot", "table"])
        self.assertEqual(snapshot["contact_observation"]["object_contact_pairs"], 2)
        endpoint_roles = [endpoint["roles"] for pair in snapshot["contacts"] for endpoint in pair["endpoints"]]
        self.assertIn(["object:switch"], endpoint_roles)

    def test_aliases_preserve_multiple_object_roles(self):
        env = fixture()
        env.target = env.seal.actor
        env.contacts = [Contact(env.seal.actor, env.table)]
        snapshot = TaskObserver("stamp_seal").observe(env)
        endpoints = snapshot["contacts"][0]["endpoints"]
        self.assertIn(["object:seal", "object:target"], [e["roles"] for e in endpoints])
        self.assertEqual(snapshot["objects"]["seal"]["contact_roles"], ["table"])
        self.assertEqual(snapshot["objects"]["target"]["contact_roles"], ["table"])

    def test_shared_articulation_does_not_assign_both_arm_roles(self):
        env = fixture(shared=True)
        shared_articulation = env.robot.left_entity
        env.contacts = [Contact(env.seal.actor, shared_articulation.links[0])]
        obj = TaskObserver("stamp_seal").observe(env)["objects"]["seal"]
        self.assertEqual(obj["contact_roles"], ["left_robot", "robot"])
        env.contacts = [Contact(env.seal.actor, shared_articulation.links[-1])]
        obj = TaskObserver("stamp_seal").observe(env)["objects"]["seal"]
        self.assertEqual(obj["contact_roles"], ["robot"])

    def test_unknown_partner_never_becomes_robot_or_gripper(self):
        env = fixture()
        mystery = Entity("looks_like_left_gripper")
        env.contacts = [Contact(env.seal.actor, mystery)]
        obj = TaskObserver("stamp_seal").observe(env)["objects"]["seal"]
        self.assertEqual(obj["contact_roles"], ["unknown"])
        self.assertEqual(obj["contact_partners"][0]["sources"], [])

    def test_reconstruction_ids_contact_order_and_body_order_do_not_change_json(self):
        snapshots = []
        for reverse in (False, True):
            env = fixture()
            env.contacts = [Contact(env.seal.actor, env.table, point_count=2, reverse=reverse),
                            Contact(env.seal.actor, env.robot.left_entity.links[2], reverse=reverse)]
            if reverse:
                env.contacts.reverse()
                for contact in env.contacts:
                    contact.points.reverse()
            snapshots.append(TaskObserver("stamp_seal").observe(env))
        self.assertEqual(json.dumps(snapshots[0], sort_keys=True), json.dumps(snapshots[1], sort_keys=True))
        serialized = json.dumps(snapshots[0], sort_keys=True)
        self.assertNotIn("entity_id", serialized)
        self.assertNotIn("per_scene_id", serialized)

    def test_baseline_is_frozen_copied_and_resettable(self):
        env = fixture("move_playingcard_away")
        observer = TaskObserver("move_playingcard_away")
        first = observer.observe(env)
        baseline = first["initial_objects"]["playingcards"]["pose"]["p"][:]
        first["initial_objects"]["playingcards"]["pose"]["p"][0] = 123
        env.playingcards.actor.pose.p[0] = 0.4
        second = observer.observe(env)
        self.assertEqual(second["initial_objects"]["playingcards"]["pose"]["p"], baseline)
        self.assertEqual(second["objects"]["playingcards"]["pose"]["p"][0], 0.4)
        observer.reset()
        self.assertEqual(observer.observations, 0)
        self.assertEqual(observer.observe(env)["initial_objects"]["playingcards"]["pose"]["p"][0], 0.4)

    def test_no_step_no_success_no_expert_and_repeat_read_is_identical(self):
        env = fixture("press_stapler")
        observer = TaskObserver("press_stapler")
        self.assertEqual(observer.observe(env), observer.observe(env))
        self.assertEqual(observer.observations, 2)

    def test_empty_contacts_are_ignored_and_missing_contact_api_is_unknown(self):
        env = fixture()
        env.contacts = [Contact(env.seal.actor, env.table, point_count=0)]
        snapshot = TaskObserver("stamp_seal").observe(env)
        self.assertEqual(snapshot["contacts"], [])
        self.assertEqual(snapshot["contact_observation"]["contacts_checked"], 1)
        del env.scene.get_contacts
        snapshot = TaskObserver("stamp_seal").observe(env)
        self.assertFalse(snapshot["contact_observation"]["complete"])
        self.assertEqual(snapshot["objects"]["seal"]["contact_status"], "unknown")
        self.assertEqual(snapshot["objects"]["seal"]["contact_roles"], ["unknown"])

    def test_missing_object_and_nonfinite_pose_are_unknown(self):
        env = fixture()
        del env.target
        env.seal.actor.pose.p[0] = float("nan")
        snapshot = TaskObserver("stamp_seal").observe(env)
        self.assertEqual(snapshot["objects"]["seal"]["pose"]["status"], "unknown")
        self.assertEqual(snapshot["objects"]["target"]["pose"]["status"], "unknown")
        self.assertFalse(snapshot["contact_observation"]["complete"])
        json.dumps(snapshot, allow_nan=False)

    def test_missing_gripper_membership_prevents_contact_exit_claim(self):
        env = fixture()
        del env.robot.left_gripper
        snapshot = TaskObserver("stamp_seal").observe(env)
        self.assertFalse(snapshot["contact_observation"]["robot_membership_complete"])
        self.assertFalse(snapshot["contact_observation"]["complete"])
        self.assertEqual(snapshot["objects"]["seal"]["contact_status"], "unknown")
        self.assertIn("unknown", snapshot["objects"]["seal"]["contact_roles"])

    def test_multi_dof_joint_mapping_and_unmapped_joint(self):
        env = fixture()
        art = env.robot.left_entity
        art.joints[0].dof = 2
        art.joints[1].dof = 2
        art.qpos = [0.5, 0.4, 0.021, 0.022]
        measured = TaskObserver("stamp_seal").observe(env)["robot"]["left"]["gripper_actual_joints"][0]
        self.assertEqual(measured["actual_qpos"], [0.021, 0.022])
        self.assertEqual(measured["active_indices"], [2, 3])
        env.robot.left_gripper = [(Joint("unmapped", art.links[2]), 1.0, 0.0)]
        measured = TaskObserver("stamp_seal").observe(env)["robot"]["left"]["gripper_actual_joints"][0]
        self.assertEqual(measured["status"], "unknown")
        self.assertIsNone(measured["active_indices"])

    def test_infinite_joint_limits_use_strict_json_encoding(self):
        env = fixture("turn_switch")
        env.switch.actor.limits = [[-float("inf"), float("inf")]]
        snapshot = TaskObserver("turn_switch").observe(env)
        self.assertEqual(snapshot["objects"]["switch"]["articulation"]["qlimits"], [["-inf", "inf"]])
        json.dumps(snapshot, allow_nan=False)

    def test_unknown_task_rejected(self):
        with self.assertRaises(ValueError):
            TaskObserver("unsupported")


if __name__ == "__main__":
    unittest.main()
