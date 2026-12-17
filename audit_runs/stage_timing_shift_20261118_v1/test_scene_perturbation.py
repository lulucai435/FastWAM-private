"""CPU-only native-sampler doubles; no simulator or torch import."""
from copy import deepcopy
import random
import types
import unittest

from scene_perturbation import install_scene_perturbation, validate_perturbation


BANDS = {
    "handover_block": [([-.245, -.235], [.005, .025]), ([-.17, -.15], [.10, .13]), ([-.065, -.055], [.225, .245])],
    "hanging_mug": [([-.245, -.235], [-.049, -.039]), ([-.21, -.19], [-.005, .005]), ([-.160, -.151], [.039, .049])],
}


def spec(task, band=0):
    xlim, ylim = BANDS[task][band]
    return {"perturbation": {"version": "native_xy_bands_v1", "band": ("near", "middle", "far")[band],
                             "xlim": xlim, "ylim": ylim,
                             "object_attribute": "box" if task == "handover_block" else "mug"}}


def make_env(task, seed=9):
    module = types.ModuleType("mock_native_" + task)
    module.__dict__["rng"] = random.Random(seed)
    exec('''
class Pose:
    def __init__(self, p, q): self.p, self.q = list(p), list(q)
class Actor:
    def __init__(self, pose, model=None): self.pose, self.model = pose, model
    def get_pose(self): return self.pose
def rand_pose(xlim, ylim, zlim=(.741,), ylim_prop=False, qpos=(1,0,0,0),
              rotate_rand=False, rotate_lim=(0,0,0)):
    x, y = rng.uniform(*xlim), rng.uniform(*ylim)
    while ylim_prop and abs(x) < .15 and y > 0: y = rng.uniform(ylim[0], 0)
    z = rng.uniform(zlim[0], zlim[-1])
    q = list(qpos)
    if rotate_rand:
        q[1:] = [rng.uniform(-v, v) for v in rotate_lim]
    return Pose([x,y,z], q)
def rand_create_actor(scene, xlim, ylim, modelname, model_id=0, **kwargs):
    return Actor(rand_pose(xlim, ylim, **kwargs), (modelname, model_id))
class Env:
    def load_actors(self):
        if self.task == "handover_block":
            p = rand_pose([-.25,-.05], [0,.25], zlim=[.842], qpos=[.981,0,0,.195],
                          rotate_rand=True, rotate_lim=[0,0,.2])
            self.box = Actor(p)
            self.target_box = Actor(rand_pose([.1,.25], [.15,.2]))
            obj = self.box
        else:
            self.mug_id = rng.randrange(10)
            self.mug = rand_create_actor(self, xlim=[-.25,-.1], ylim=[-.05,.05],
                ylim_prop=True, modelname="039_mug", model_id=self.mug_id,
                rotate_rand=True, rotate_lim=[0,1.57,0], qpos=[.707,.707,0,0])
            self.rack = Actor(rand_pose([.1,.3], [.13,.17], rotate_rand=True,
                                       rotate_lim=[0,.2,0], qpos=[-.22,-.22,.67,.67]))
            obj = self.mug
        self.prohibited_pose = list(obj.get_pose().p)
        if getattr(self, "fail", False): raise RuntimeError("Native creation failure")
''', module.__dict__)
    env = module.Env()
    env.task = task
    return env, module


class ScenePerturbationTests(unittest.TestCase):
    def test_native_rng_and_nontarget_fields_preserved(self):
        # Multiple seeds exercise the native mug ylim_prop rejection branch.
        for task in BANDS:
            for band in range(3):
                for seed in range(12):
                    with self.subTest(task=task, band=band, seed=seed):
                        baseline, native_module = make_env(task, seed)
                        baseline.load_actors()
                        env, module = make_env(task, seed)
                        original_pose, original_create = module.rand_pose, module.rand_create_actor
                        install_scene_perturbation(env, task, spec(task, band))
                        env.load_actors()
                        self.assertIs(module.rand_pose, original_pose)
                        self.assertIs(module.rand_create_actor, original_create)
                        metadata = env._sr_initial_perturbation
                        attr = metadata["object_attribute"]
                        pose, old = getattr(env, attr).get_pose(), getattr(baseline, attr).get_pose()
                        self.assertEqual(pose.p[2], old.p[2])
                        self.assertEqual(pose.q, old.q)
                        self.assertEqual(getattr(env, attr).model, getattr(baseline, attr).model)
                        self.assertEqual(metadata["original_sampled_pose"], {"p": old.p, "q": old.q})
                        self.assertEqual(env.prohibited_pose, pose.p)
                        for axis, coord in (("xlim", 0), ("ylim", 1)):
                            low, high = spec(task, band)["perturbation"][axis]
                            self.assertGreaterEqual(pose.p[coord], low)
                            self.assertLessEqual(pose.p[coord], high)
                        target = "target_box" if task == "handover_block" else "rack"
                        self.assertEqual(vars(getattr(env, target).get_pose()), vars(getattr(baseline, target).get_pose()))
                        self.assertEqual(module.rng.getstate(), native_module.rng.getstate())

    def test_replay_and_install_update_do_not_stack(self):
        for task in BANDS:
            env, module = make_env(task)
            install_scene_perturbation(env, task, spec(task))
            wrapper = env.load_actors
            env.load_actors()
            first = deepcopy(env._sr_initial_perturbation)
            module.rng.seed(9)
            install_scene_perturbation(env, task, spec(task))
            self.assertIs(env.load_actors, wrapper)
            env.load_actors()
            self.assertEqual(env._sr_initial_perturbation, first)
            module.rng.seed(9)
            install_scene_perturbation(env, task, spec(task, 2))
            env.load_actors()
            self.assertEqual(env._sr_initial_perturbation["band"], "far")

    def test_hooks_restored_after_native_error(self):
        for task in BANDS:
            env, module = make_env(task)
            original_pose, original_create = module.rand_pose, module.rand_create_actor
            env.fail = True
            install_scene_perturbation(env, task, spec(task))
            with self.assertRaisesRegex(RuntimeError, "Native creation failure"):
                env.load_actors()
            self.assertIs(module.rand_pose, original_pose)
            self.assertIs(module.rand_create_actor, original_create)
            self.assertIsNone(env._sr_initial_perturbation)
            self.assertFalse(env._sr_perturbation_state["busy"])

    def test_nested_mug_hook_restored_when_creation_raises(self):
        env, module = make_env("hanging_mug")
        exec('''
def failing_create(scene, xlim, ylim, modelname, model_id=0, **kwargs):
    rand_pose(xlim, ylim, **kwargs)
    raise RuntimeError("Mug constructor failure")
''', module.__dict__)
        module.rand_create_actor = module.failing_create
        original_pose, original_create = module.rand_pose, module.rand_create_actor
        install_scene_perturbation(env, "hanging_mug", spec("hanging_mug"))
        with self.assertRaisesRegex(RuntimeError, "Mug constructor failure"):
            env.load_actors()
        self.assertIs(module.rand_pose, original_pose)
        self.assertIs(module.rand_create_actor, original_create)
        self.assertFalse(env._sr_perturbation_state["busy"])

    def test_reject_illegal_rectangles_and_object(self):
        invalid = [("handover_block", "xlim", [-.26, -.24]),
                   ("handover_block", "ylim", [0, .26]),
                   ("hanging_mug", "xlim", [-.16, -.11]),
                   ("hanging_mug", "ylim", [-.06, -.04]),
                   ("hanging_mug", "xlim", [float("nan"), -.2]),
                   ("hanging_mug", "xlim", [-.2, -.24]),
                   ("handover_block", "object_attribute", "target_box")]
        for task, key, value in invalid:
            request = deepcopy(spec(task, 2))
            request["perturbation"][key] = value
            with self.subTest(task=task, key=key, value=value), self.assertRaises(ValueError):
                validate_perturbation(task, request)

    def test_exactly_one_sampler_match_is_required(self):
        env, module = make_env("handover_block")
        exec('''
def missing(self): self.box = Actor(rand_pose([-.24,-.23], [0,.25]))
def duplicate(self):
    self.box = Actor(rand_pose([-.25,-.05], [0,.25]))
    self.box = Actor(rand_pose([-.25,-.05], [0,.25]))
''', module.__dict__)
        for name in ("missing", "duplicate"):
            env.load_actors = types.MethodType(module.__dict__[name], env)
            if hasattr(env, "_sr_perturbation_state"):
                del env._sr_perturbation_state
            original = module.rand_pose
            install_scene_perturbation(env, "handover_block", spec("handover_block"))
            with self.assertRaises(RuntimeError):
                env.load_actors()
            self.assertIs(module.rand_pose, original)


if __name__ == "__main__":
    unittest.main()
