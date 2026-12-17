"""Prospective native-domain XY shifts, applied before actor creation/stability.

The native sampler runs unchanged, including any ylim_prop rejection draw.
Its sampled XY is then mapped into the frozen band. This preserves the global
RNG stream; it does not claim uniform sampling within the requested band.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import inspect
import math


VERSION = "native_xy_bands_v1"
NATIVE = {
    "handover_block": {"object_attribute": "box", "xlim": [-0.25, -0.05], "ylim": [0.0, 0.25]},
    "hanging_mug": {"object_attribute": "mug", "xlim": [-0.25, -0.1], "ylim": [-0.05, 0.05]},
}


def _limits(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Expected two finite ordered coordinate bounds")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError("Expected two finite ordered coordinate bounds")
    if value[0] > value[1]:
        raise ValueError("Coordinate bounds are reversed")
    return [float(x) for x in value]


def validate_perturbation(task, spec):
    if task not in NATIVE:
        raise ValueError(("Unsupported perturbation task", task))
    config = deepcopy(spec["perturbation"])
    native = NATIVE[task]
    if config.get("version") != VERSION or config.get("band") not in {"near", "middle", "far"}:
        raise ValueError("Unsupported perturbation version/band")
    if config.get("object_attribute") != native["object_attribute"]:
        raise ValueError("Perturbation targets the wrong task object")
    for axis in ("xlim", "ylim"):
        config[axis] = _limits(config[axis])
        if config[axis][0] < native[axis][0] or config[axis][1] > native[axis][1]:
            raise ValueError(("Perturbation exceeds native domain", task, axis))
    # Native ylim_prop excludes x > -.15 AND y > 0 in this all-negative X domain.
    if task == "hanging_mug" and config["xlim"][1] > -0.15 and config["ylim"][1] > 0:
        raise ValueError("Mug rectangle intersects the native ylim_prop exclusion")
    return config


def _pose_dict(pose):
    result = {"p": [float(x) for x in pose.p], "q": [float(x) for x in pose.q]}
    if len(result["p"]) != 3 or len(result["q"]) != 4 or not all(
            math.isfinite(x) for values in result.values() for x in values):
        raise ValueError("Invalid native object pose")
    return result


@contextmanager
def _temporary_hook(namespace, key, replacement):
    original = namespace[key]
    namespace[key] = replacement
    try:
        yield
    finally:
        namespace[key] = original


def _arguments(function, args, kwargs):
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def _sampler_hook(original, native, config, samples):
    @wraps(original)
    def sample(*args, **kwargs):
        params = _arguments(original, args, kwargs)
        pose = original(*args, **kwargs)
        if list(params["xlim"]) != native["xlim"] or list(params["ylim"]) != native["ylim"]:
            return pose
        if samples:
            raise RuntimeError("Target object sampler matched more than once")
        before = _pose_dict(pose)
        mapped = list(before["p"])
        for axis, coordinate in (("xlim", 0), ("ylim", 1)):
            low, high = native[axis]
            # SAPIEN stores sampled positions as float32; allow its rounding.
            fraction = (mapped[coordinate] - low) / (high - low)
            if not -1e-6 <= fraction <= 1 + 1e-6:
                raise ValueError("Native sample fell outside its declared range")
            fraction = min(1.0, max(0.0, fraction))
            requested = config[axis]
            mapped[coordinate] = requested[0] + fraction * (requested[1] - requested[0])
        pose = type(pose)(p=mapped, q=before["q"])
        samples.append({"original_sampled_pose": before, "mapped_sampled_pose": _pose_dict(pose)})
        return pose
    return sample


def install_scene_perturbation(env, task, spec):
    """Install once, then update the frozen case before each setup_demo call.

Only this environment's load_actors is wrapped. Shared sampler globals are
patched briefly during that synchronous call and restored even on failure.
"""
    config = validate_perturbation(task, spec)
    state = getattr(env, "_sr_perturbation_state", None)
    if state is not None:
        if state["task"] != task or state["busy"]:
            raise RuntimeError("Cannot change task or mutate an active perturbation")
        state["config"] = config
        env._sr_initial_perturbation = None
        return

    original_load = env.load_actors
    function = getattr(original_load, "__func__", original_load)
    namespace = function.__globals__
    state = {"task": task, "config": config, "busy": False}

    @wraps(original_load)
    def load_actors():
        if state["busy"]:
            raise RuntimeError("Scene perturbation cannot be entered recursively")
        state["busy"] = True
        env._sr_initial_perturbation = None
        current = deepcopy(state["config"])
        samples = []
        native = NATIVE[task]
        try:
            if task == "handover_block":
                sampler = namespace["rand_pose"]
                with _temporary_hook(namespace, "rand_pose", _sampler_hook(sampler, native, current, samples)):
                    result = original_load()
            else:
                create = namespace["rand_create_actor"]

                @wraps(create)
                def create_mug(*args, **kwargs):
                    params = _arguments(create, args, kwargs)
                    if params.get("modelname") != "039_mug":
                        return create(*args, **kwargs)
                    sampler_namespace = create.__globals__
                    sampler = sampler_namespace["rand_pose"]
                    with _temporary_hook(sampler_namespace, "rand_pose",
                                         _sampler_hook(sampler, native, current, samples)):
                        return create(*args, **kwargs)

                with _temporary_hook(namespace, "rand_create_actor", create_mug):
                    result = original_load()
            if len(samples) != 1:
                raise RuntimeError(("Expected exactly one target object sample", len(samples)))
            birth = _pose_dict(getattr(env, current["object_attribute"]).get_pose())
            env._sr_initial_perturbation = {
                "version": VERSION, "task": task, "band": current["band"],
                "object_attribute": current["object_attribute"], "requested": current,
                "native_xy_bounds": {axis: list(native[axis]) for axis in ("xlim", "ylim")},
                "mapping": "native_full_interval_affine_after_unchanged_sampling",
                "uniform_in_requested_band_claimed": False,
                "native_random_draws_preserved": True,
                "sampler_match_count": 1, **samples[0], "object_birth_pose": birth,
            }
            return result
        finally:
            state["busy"] = False

    env._sr_perturbation_state = state
    env._sr_initial_perturbation = None
    env.load_actors = load_actors
