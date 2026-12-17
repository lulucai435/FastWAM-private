"""Probe real RoboTwin task setup/observations without loading a policy.

Reuse the evaluation entrypoint's configuration assembly. Only its policy factory
and rollout callback are replaced in this process; simulator/task code is unchanged.
The completion exception prevents main() from writing a fake success-rate result.
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import runpy
import sys


class ProbeFinished(Exception):
    def __init__(self, result):
        self.result = result


def validate_observation(observation):
    import numpy as np
    cameras = {}
    for name in ("head_camera", "left_camera", "right_camera"):
        rgb = np.asarray(observation["observation"][name]["rgb"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1:
            raise ValueError(f"Invalid RGB shape for {name}: {rgb.shape}")
        if not np.isfinite(rgb).all():
            raise ValueError(f"Nonfinite pixels: {name}")
        cameras[name] = {"shape": list(rgb.shape), "dtype": str(rgb.dtype)}
    state = np.asarray(observation["joint_action"]["vector"])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid joint state: {state.shape}")
    return {"cameras": cameras, "joint_state_shape": list(state.shape), "finite": True}


def setup_probe(task_name, task, config, model, st_seed, **unused):
    assert model is None
    config = dict(config, eval_mode=True, render_freq=0)
    initialized = False
    print(json.dumps({"stage": "before_task_setup", "task": task_name, "seed": st_seed}), flush=True)
    try:
        task.setup_demo(now_ep_num=0, seed=st_seed, is_test=True, **config)
        initialized = True
        print("TASK_SETUP_PASSED", flush=True)
        result = validate_observation(task.get_obs())
        result.update(passed=True, task=task_name, task_config=config["task_config"],
                      initial_seed=st_seed, full_task_initialized=True,
                      policy_loaded=False, expert_admission_verified=False,
                      policy_quality_verified=False)
    finally:
        if initialized:
            task.close_env()
    raise ProbeFinished(result)


def run_probe(main, usr_args, probe=setup_probe):
    namespace = main.__globals__
    original_factory = namespace["eval_function_decorator"]
    original_eval = namespace["eval_policy"]
    calls = []

    def no_policy_factory(policy_name, method):
        if method != "get_model":
            raise RuntimeError(f"Unexpected policy method request: {method}")
        calls.append(method)
        return lambda _: None

    namespace["eval_function_decorator"] = no_policy_factory
    namespace["eval_policy"] = probe
    try:
        try:
            main(usr_args)
        except ProbeFinished as finished:
            assert calls == ["get_model"]
            return finished.result
        raise RuntimeError("Entrypoint returned without completing setup probe")
    finally:
        namespace["eval_function_decorator"] = original_factory
        namespace["eval_policy"] = original_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=("demo_clean", "demo_randomized"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root, output = args.robotwin_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    faulthandler.enable(all_threads=True)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script")]
    entrypoint = runpy.run_path(str(root / "script/eval_policy.py"), run_name="task_setup_probe")
    result = run_probe(entrypoint["main"], {
        "task_name": "click_alarmclock", "task_config": args.condition,
        "ckpt_setting": "diagnostic-no-checkpoint", "policy_name": "fastwam_policy",
        "instruction_type": "unseen", "eval_num_episodes": 1, "seed": args.seed,
        "eval_output_dir": str(output / "entrypoint_outputs"),
    })
    assert not list(output.rglob("_result_*.txt")), "Diagnostic must not write success-rate files"
    with (output / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
