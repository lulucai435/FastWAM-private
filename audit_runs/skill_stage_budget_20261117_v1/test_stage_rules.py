"""CPU checks for causal trigger and native contact-role semantics."""
import copy
import json
from types import SimpleNamespace
import unittest

from stage_controller import StageController
from stage_observer import StageObserver


def state(*, x=0., z=.8, distance=.4, roles=("table",), command=1.):
    return {"schema_version": 1, "task": "hanging_mug", "valid": True,
            "object": {"name": "mug", "pose": {"p": [x, 0., z], "q": [1., 0., 0., 0.]}},
            "robot": {
                "left": {"tcp_world_pose": [x-distance, 0., z, 1., 0., 0., 0.], "gripper_command": command},
                "right": {"tcp_world_pose": [1., 0., .8, 1., 0., 0., 0.], "gripper_command": command}},
            "object_contact_roles": list(roles),
            "object_contact_partners": [{"name": role, "roles": [role]} for role in roles],
            "contact_observation": {"complete": True}}


class ControllerTests(unittest.TestCase):
    def test_three_arms_share_first_plan_and_each_upgrade_once_at_own_stage(self):
        trajectory = [state(), state(distance=.24),
                      state(distance=.07, roles=("table", "left_gripper")),
                      state(x=.02, z=.84, distance=.07, roles=("left_gripper",)),
                      state(x=.04, z=.85, distance=.07, roles=("left_gripper",))]
        expected = {"fixed97": [97]*5, "acquire_once": [97, 165, 97, 97, 97],
                    "transport_once": [97, 97, 97, 165, 97]}
        for arm, budgets in expected.items():
            control = StageController(arm)
            rows = [control.decide(s, i) for i, s in enumerate(trajectory)]
            self.assertEqual([r["budget"] for r in rows], budgets)
            self.assertEqual(sum(r["triggered"] for r in rows), int(arm != "fixed97"))
            json.dumps(rows, allow_nan=False)

    def test_contact_onset_can_trigger_without_distance_change(self):
        c = StageController("acquire_once")
        c.decide(state(distance=.08), 0)
        r = c.decide(state(distance=.08, roles=("table", "left_gripper")), 1)
        self.assertEqual(r["budget"], 165)
        self.assertTrue(r["metrics"]["sides"]["left"]["new_gripper_contact"])

    def test_closed_command_or_robot_arm_contact_does_not_mean_grasp(self):
        for roles in (("table",), ("table", "left_robot")):
            c = StageController("acquire_once")
            c.decide(state(distance=.07), 0)
            r = c.decide(state(distance=.07, roles=roles, command=0.), 1)
            self.assertEqual(r["budget"], 97)

    def test_transport_requires_consecutive_contact_lift_motion_and_no_support(self):
        bad_cases = [
            (state(), state(x=.03, z=.85, roles=("left_gripper",))),
            (state(roles=("left_gripper",)), state(x=.03, z=.85, roles=("left_gripper", "table"))),
            (state(roles=("left_gripper",)), state(x=.03, z=.85, roles=("left_gripper", "target"))),
            (state(roles=("left_gripper",)), state(x=.03, z=.79, roles=("left_gripper",))),
            (state(roles=("left_gripper",)), state(x=.03, z=.85, roles=())),
        ]
        for first, second in bad_cases:
            c = StageController("transport_once")
            c.decide(first, 0)
            self.assertEqual(c.decide(second, 1)["budget"], 97)
        c = StageController("transport_once")
        c.decide(state(), 0)
        c.decide(state(z=.85, roles=("left_gripper",)), 1)
        self.assertEqual(c.decide(state(z=.85, roles=("left_gripper",)), 2)["budget"], 97)
        self.assertEqual(c.decide(state(x=.01, z=.85, roles=("left_gripper",)), 3)["budget"], 165)

    def test_missing_observation_breaks_history_and_initial_reference_is_not_invented(self):
        c = StageController("acquire_once")
        c.decide(state(), 0)
        self.assertEqual(c.decide(None, 1)["phase"], "unknown")
        self.assertEqual(c.decide(state(distance=.06, roles=("table", "left_gripper")), 2)["budget"], 97)
        self.assertEqual(c.decide(state(distance=.06, roles=("table", "left_gripper")), 3)["budget"], 97)
        c = StageController("transport_once")
        c.decide(None, 0)
        c.decide(state(z=.8, roles=("left_gripper",)), 1)
        self.assertEqual(c.decide(state(x=.03, z=.9, roles=("left_gripper",)), 2)["budget"], 97)

    def test_unknown_contact_partner_blocks_transport(self):
        c = StageController("transport_once")
        c.decide(state(roles=("left_gripper",)), 0)
        s = state(x=.03, z=.85, roles=("left_gripper",))
        s["object_contact_partners"].append({"name": "unregistered_obstacle", "roles": []})
        self.assertEqual(c.decide(s, 1)["budget"], 97)

    def test_reset_and_plan_index_are_strict(self):
        c = StageController("acquire_once")
        c.decide(state(), 0)
        self.assertEqual(c.decide(state(distance=.1), 1)["budget"], 165)
        with self.assertRaises(ValueError):
            c.decide(state(), 1)
        c.reset()
        self.assertEqual(c.decide(state(), 0)["budget"], 97)
        self.assertEqual(c.decide(state(distance=.1), 1)["budget"], 165)

    def test_mutating_caller_snapshot_cannot_change_recorded_history(self):
        c = StageController("acquire_once")
        s = state(distance=.4)
        c.decide(s, 0)
        s["robot"]["left"]["tcp_world_pose"][0] = -.01
        self.assertEqual(c.decide(state(distance=.24), 1)["budget"], 165)

    def test_bad_interface_is_not_silently_converted_to_unknown(self):
        c = StageController("fixed97")
        with self.assertRaises(KeyError):
            c.decide({"valid": True, "schema_version": 1}, 0)


class Entity:
    def __init__(self, name, ident, p=(0., 0., .8)):
        self.name, self.per_scene_id = name, ident
        self.pose = SimpleNamespace(p=p, q=(1., 0., 0., 0.))

    def get_name(self): return self.name
    def get_pose(self): return self.pose


class Joint:
    def __init__(self, name, child): self.name, self.child_link = name, child
    def get_name(self): return self.name


class Articulation:
    def __init__(self, links, joint): self.links, self.joint = links, joint
    def get_links(self): return self.links
    def get_active_joints(self): return [self.joint]
    def get_qpos(self): return [.021]


def environment(offset=0):
    env = SimpleNamespace()
    obj, target, table, ground = [Entity(n, offset+i) for i, n in enumerate(("mug", "rack", "table", "ground"), 1)]
    env.mug, env.rack, env.table = SimpleNamespace(actor=obj, get_pose=obj.get_pose), SimpleNamespace(actor=target, get_pose=target.get_pose), table
    robot = SimpleNamespace()
    parts = {}
    for i, side in enumerate(("left", "right")):
        finger, wrist = Entity(side+"_finger", offset+10+i*2), Entity(side+"_wrist", offset+11+i*2)
        joint = Joint(side+"_finger_joint", finger)
        setattr(robot, side+"_entity", Articulation([finger, wrist], joint))
        setattr(robot, side+"_gripper", [(joint, 1., 0.)])
        setattr(robot, side+"_fix_gripper_name", [])
        setattr(robot, "get_"+side+"_gripper_val", lambda: 0.)
        setattr(robot, "get_"+side+"_tcp_pose", lambda: [-.3, 0., .8, 1., 0., 0., 0.])
        parts[side+"_finger"], parts[side+"_wrist"] = finger, wrist
    def forbidden(*args, **kwargs): raise AssertionError("Observer accessed mutating/future interface")
    contacts = []
    env.scene = SimpleNamespace(get_all_actors=lambda: [obj, target, table, ground],
                                get_contacts=lambda: contacts, step=forbidden)
    env.robot, env.get_obs, env.check_success, env.play_once = robot, forbidden, forbidden, forbidden
    def contact(a, b, points=True):
        return SimpleNamespace(bodies=[SimpleNamespace(entity=a), SimpleNamespace(entity=b)],
                               points=[object()] if points else [])
    contacts.extend([contact(table, obj), contact(parts["left_finger"], obj),
                     contact(obj, parts["right_wrist"]), contact(obj, parts["right_finger"], False)])
    return env


class ObserverTests(unittest.TestCase):
    def test_native_entity_roles_actual_joint_and_no_mutation(self):
        env = environment()
        obs = StageObserver("hanging_mug")
        first = obs.observe(env)
        self.assertEqual(first["object_contact_roles"], ["left_gripper", "left_robot", "right_robot", "table"])
        self.assertEqual(first["robot"]["left"]["gripper_actual_joints"][0]["actual_qpos"], .021)
        self.assertEqual(first["robot"]["left"]["gripper_command"], 0.)
        self.assertEqual(first, obs.observe(env))
        json.dumps(first, allow_nan=False)

    def test_process_local_entity_ids_do_not_change_exported_state(self):
        a = StageObserver("hanging_mug").observe(environment(offset=0))
        b = StageObserver("hanging_mug").observe(environment(offset=10000))
        self.assertEqual(a, b)
        self.assertNotIn("entity_id", json.dumps(a))

    def test_malformed_robot_contact_mapping_fails_fast(self):
        env = environment()
        env.robot.left_gripper = []
        with self.assertRaises(ValueError):
            StageObserver("hanging_mug").observe(env)


if __name__ == "__main__":
    unittest.main()
