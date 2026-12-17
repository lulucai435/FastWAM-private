#!/usr/bin/env python3
"""Bounded, model-free SAPIEN diagnostics. Never allocates cluster resources.

Run on the same GPU image/overlay as evaluation. Child processes isolate native
crashes; a successful import or CUDA test is NOT evidence of working rendering.
"""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys


ENV_KEYS = (
    "NVIDIA_DRIVER_CAPABILITIES", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH",
    "PYTHONPATH", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "DISPLAY",
    "SAPIEN_VULKAN_LIBRARY_PATH", "__EGL_VENDOR_LIBRARY_FILENAMES",
)


def run_logged(command, path, timeout=120, *, env=None, cwd=None):
    """Keep native stderr and timeout evidence without retrying a failed stage."""
    with Path(path).open("x") as stream:
        try:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout, env=env, cwd=cwd, check=False)
            return {"returncode": result.returncode, "timed_out": False}
        except subprocess.TimeoutExpired:
            return {"returncode": None, "timed_out": True}


def stage(name):
    print(json.dumps({"stage": name}), flush=True)
    maps = Path("/proc/self/maps")
    if maps.exists():
        libraries = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                            if any(key in line.lower() for key in
                                   ("libcuda", "libnvidia", "libvulkan", "libglx", "libegl"))})
        print(json.dumps({"loaded_driver_libraries": libraries}), flush=True)


def child(mode, robotwin_root):
    faulthandler.enable(all_threads=True)
    faulthandler.dump_traceback_later(90, repeat=False)
    stage("child_start:" + mode)
    if mode == "cuda":
        import torch
        stage("torch_imported")
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        value = torch.ones(1, device="cuda").sum().item()
        print(json.dumps({"gpu": torch.cuda.get_device_name(0),
                          "torch": torch.__version__, "cuda_test": value}), flush=True)
    elif mode == "original":
        # Exact frozen RoboTwin self-test, including its ray tracing settings.
        runpy.run_path(str(robotwin_root / "script/test_render.py"), run_name="__main__")
    else:
        import numpy as np
        import sapien.core as sapien
        from sapien.render import set_global_config
        stage("sapien_imported")
        engine = sapien.Engine()
        stage("engine_created")
        set_global_config(max_num_materials=50000, max_num_textures=50000)
        stage("before_renderer")
        renderer = sapien.SapienRenderer()
        stage("renderer_created")
        engine.set_renderer(renderer)
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("oidn")
        stage("rt_configured")
        scene = engine.create_scene(sapien.SceneConfig())
        stage("scene_created")
        camera = scene.add_camera("diagnostic", 64, 64, 1.0, 0.1, 10.0)
        stage("camera_created")
        scene.update_render()
        stage("scene_updated")
        camera.take_picture()
        stage("picture_taken")
        color = camera.get_picture("Color")
        assert color.shape == (64, 64, 4) and np.isfinite(color).all()
        print(json.dumps({"camera_shape": list(color.shape), "finite": True}), flush=True)
    stage("child_completed:" + mode)
    faulthandler.cancel_dump_traceback_later()


def passed(mode, result, log):
    # RoboTwin's original self-test can exit(0) after printing Render Error.
    return (result["returncode"] == 0 and not result["timed_out"]
            and f'child_completed:{mode}' in log
            and (mode != "original" or ("Render Well" in log and "Render Error" not in log)))


def diagnose(robotwin_root, output):
    test_path = robotwin_root / "script/test_render.py"
    if not test_path.is_file():
        raise FileNotFoundError(test_path)
    output.mkdir(parents=True, exist_ok=False)
    inventory = {"environment": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
                 "robotwin_root": str(robotwin_root), "python": sys.executable,
                 "self_test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
                 "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "icd_files": {}}
    for directory in ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d",
                      "/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d"):
        for path in sorted(Path(directory).glob("*.json")):
            inventory["icd_files"][str(path)] = path.read_text()
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    for name, command in (
        ("hardware", ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv"]),
        ("driver_libraries", ["ldconfig", "-p"]),
        ("vulkan", ["vulkaninfo", "--summary"]),
    ):
        if shutil.which(command[0]):
            inventory[name] = run_logged(command, output / (name + ".log"), timeout=30)
        else:
            inventory[name] = {"unavailable": True}
    env = os.environ.copy()
    env.update(PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", VK_LOADER_DEBUG="error,warn,driver")
    results = {}
    for mode in ("cuda", "original", "instrumented"):
        log = output / (mode + ".log")
        results[mode] = run_logged(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--child", mode,
             "--robotwin-root", str(robotwin_root)], log, env=env, cwd=robotwin_root)
        results[mode]["passed"] = passed(mode, results[mode], log.read_text(errors="replace"))
        print(json.dumps({"test": mode, **results[mode]}), flush=True)
        (output / "stages.json").write_text(json.dumps(results, indent=2) + "\n")
    result = {"passed": all(r["passed"] for r in results.values()), "tests": results,
              "policy_loaded": False, "policy_quality_verified": False,
              "note": "No driver or simulator settings repaired; model-free diagnostics only."}
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child", choices=("cuda", "original", "instrumented"))
    args = parser.parse_args()
    if args.child:
        child(args.child, args.robotwin_root.resolve())
    else:
        if args.output is None:
            parser.error("--output is required unless --child is used")
        result = diagnose(args.robotwin_root.resolve(), args.output.resolve())
        raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
