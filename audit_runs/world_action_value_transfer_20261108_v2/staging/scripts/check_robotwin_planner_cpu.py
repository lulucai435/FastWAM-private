"""Model-free CPU compatibility gate for the RoboTwin mplib collision bridge."""
import argparse
import faulthandler
import importlib.metadata
import json
from pathlib import Path


def check():
    import numpy as np
    from packaging.requirements import Requirement
    import mplib

    requirements = importlib.metadata.requires("mplib") or []
    for raw in requirements:
        requirement = Requirement(raw)
        if requirement.name.lower() == "numpy" and (
            requirement.marker is None or requirement.marker.evaluate()
        ):
            if np.__version__ not in requirement.specifier:
                raise RuntimeError(f"mplib requires {raw}; loaded numpy {np.__version__}. Refusing native calls.")
    print(json.dumps({"numpy": np.__version__, "mplib": mplib.__version__,
                      "numpy_path": np.__file__}), flush=True)
    from mplib.collision_detection.fcl import Box
    for dtype in (np.float32, np.float64):
        side = np.array([0.2, 0.4, 0.6], dtype=dtype)
        box = Box(side=side)
        np.testing.assert_allclose(np.asarray(box.side).reshape(-1), side)
    print("BOX_CONSTRUCTORS_PASSED", flush=True)

    import sapien
    from mplib.sapien_utils.conversion import SapienPlanningWorld
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[0.1, 0.2, 0.3])
    actor = builder.build_static(name="diagnostic_box")
    world = SapienPlanningWorld(scene)
    world.update_from_simulation()
    assert actor is not None
    print("PHYSX_TO_MPLIB_WORLD_PASSED", flush=True)

    import cv2
    import h5py
    import torch
    values = np.arange(14, dtype=np.float32)
    np.testing.assert_array_equal(torch.from_numpy(values).numpy(), values)
    pixels = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    assert cv2.resize(pixels, (2, 2)).shape == (2, 2, 3)
    with h5py.File("planner-smoke-in-memory.h5", "w", driver="core", backing_store=False) as file:
        file.create_dataset("values", data=values)
        np.testing.assert_array_equal(file["values"][:], values)
    return {"passed": True, "numpy": np.__version__, "numpy_path": np.__file__,
            "mplib": mplib.__version__, "box_float32_float64": True,
            "physx_collision_world": True, "torch_numpy_roundtrip": True,
            "opencv_resize": True, "h5py_roundtrip": True,
            "full_robot_task_initialized": False, "gpu_render_verified": False,
            "policy_quality_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    faulthandler.enable(all_threads=True)
    result = check()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
