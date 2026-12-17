"""Run one paired RoboTwin L3 condition through its official evaluator."""
import argparse
import functools
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import types

from group_attention import remove_edges


ROOT = Path(__file__).resolve().parents[1]
EVAL_SOURCE = Path(os.environ["FASTWAM_L3_EVAL_SOURCE"]).resolve()
PROFILE = ROOT / "profile_analysis_v1"
CONTROLS = ROOT / "gpu_causal_pilot_v1/random_controls.json"


def targets_for(variant):
    video = json.loads((PROFILE / "candidate_video_heads.json").read_text())["heads"]
    action = json.loads((PROFILE / "candidate_action_heads.json").read_text())["heads"]
    selected = [(x["layer"], x["head"], "video") for x in video]
    selected += [(x["layer"], x["head"], "action") for x in action]
    assert len(selected) == 10 and len({(l, h) for l, h, _ in selected}) == 10
    if variant == "full":
        return []
    if variant == "preferred":
        return selected
    if variant == "nonpreferred":
        return [(l, h, "action" if m == "video" else "video") for l, h, m in selected]
    if variant == "random_nonpreferred":
        controls = json.loads(CONTROLS.read_text())
        return [(controls[f"{l}:{h}"]["layer"], controls[f"{l}:{h}"]["head"],
                 "action" if m == "video" else "video") for l, h, m in selected]
    raise ValueError(variant)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("full", "preferred", "nonpreferred", "random_nonpreferred"), required=True)
    parser.add_argument("--task", default="click_alarmclock")
    parser.add_argument("--task-config", default="demo_randomized")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.episodes > 0
    assert args.task_config in ("demo_clean", "demo_randomized")
    args.output.mkdir(parents=True, exist_ok=False)
    targets = targets_for(args.variant)
    sys.path.insert(0, str(EVAL_SOURCE))
    sys.path.insert(0, str(EVAL_SOURCE / "src"))
    original = importlib.import_module("experiments.robotwin.fastwam_policy.deploy_policy")
    proxy = types.ModuleType("fastwam_policy")
    counts = []

    def get_model(usr_args):
        policy = original.get_model(usr_args)
        if not targets:
            return policy
        inference = policy.model.infer_action

        @functools.wraps(inference)
        def wrapped(*call_args, **call_kwargs):
            with remove_edges(policy.model, targets) as call_counts:
                result = inference(*call_args, **call_kwargs)
            expected = int(call_kwargs["num_inference_steps"])
            assert set(call_counts) == {layer for layer, _, _ in targets}
            assert all(n == expected for n in call_counts.values()), call_counts
            counts.append(dict(call_counts))
            return result

        policy.model.infer_action = wrapped
        return policy

    proxy.get_model = get_model
    proxy.eval = original.eval
    proxy.reset_model = original.reset_model
    sys.modules["fastwam_policy"] = proxy
    overrides = {
        "task_name": args.task,
        "task_config": args.task_config,
        "ckpt_setting": os.environ["FASTWAM_L3_CHECKPOINT"],
        "seed": 42,
        "policy_name": "fastwam_policy",
        "instruction_type": "unseen",
        "eval_num_episodes": args.episodes,
        "sim_cfg_path": str(EVAL_SOURCE / "configs/sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_release_1e-4",
        "eval_output_dir": str(args.output),
        "mixed_precision": "bf16",
        "device": "cuda",
        "dataset_stats_path": os.environ["FASTWAM_L3_STATS"],
        "action_horizon": 32,
        "replan_steps": 24,
        "num_inference_steps": 10,
        "sigma_shift": 5.0,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "timing_enabled": False,
        "horizon_audit_enabled": True,
        "skip_get_obs_within_replan": True,
    }
    # The official CLI uses literal_eval-compatible values for overrides.
    sys.argv = [str(EVAL_SOURCE / "third_party/RoboTwin/script/eval_policy.py"),
                "--config", str(EVAL_SOURCE / "experiments/robotwin/fastwam_policy/deploy_policy.yml"),
                "--overrides"]
    for key, value in overrides.items():
        sys.argv.extend([f"--{key}", repr(value)])
    runpy.run_path(sys.argv[0], run_name="__main__")
    assert args.variant == "full" or counts, "No Action-DiT intervention was reached"
    (args.output / "intervention_trace.json").write_text(json.dumps({
        "variant": args.variant, "targets": targets,
        "planning_calls_with_intervention": len(counts), "layer_call_counts": counts,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
