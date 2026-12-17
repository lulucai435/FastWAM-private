"""Apply three pre-lift upgrades in new rollouts paired to archived fixed97 controls."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "phase_budget_closed_loop_20261125_v1"
TASK = "hanging_mug"
RUNS = ROOT / "runs"
ROBOT = PARENT / "robotwin_root"
os.chdir(ROBOT)
sys.path.insert(0, str(ROBOT / "script"))

import eval_policy as driver
from common import canonical_pair, case, load_episode, masks, sha, write
from scene_perturbation import install_scene_perturbation
from sr_adapter import restore_rng
from stage_observer import StageObserver

FROZEN = json.loads((ROOT / "windows.json").read_text())
CASES = FROZEN["interventions"]


class Window:
    def __init__(self, numbers):
        self.numbers = numbers
        self.high = 0

    def decide(self, snapshot, index):
        use_high = index + 1 in self.numbers
        self.high += int(use_high)
        return dict(arm="prelift150", plan_index=index, budget=150 if use_high else 97,
                    phase="frozen_baseline_window", triggered=use_high,
                    state_known=True, upgrade_count=self.high, privileged_state_used=False,
                    decision_input="frozen_scene_window_and_current_plan_number")


def matched_rollout(env, args, policy, spec, video_size):
    scene = spec["scene"]
    index = spec["baseline_case_id"]
    control = load_episode(TASK, "search", index)
    assert control["success"] == spec["baseline_success"]
    assert sha(spec["baseline_file"]) == spec["baseline_sha256"]
    assert control["canonical_scene_id"] == scene and control["scene_seed"] == spec["seed"]
    pair = canonical_pair(TASK, index)
    install_scene_perturbation(env, TASK, case(TASK, index))
    restore_rng(pair["setup_rng"])
    env.setup_demo(now_ep_num=scene, seed=pair["scene_seed"], is_test=True, **args)
    env.set_instruction(instruction=pair["instruction"])
    env.get_obs()
    restore_rng(pair["rollout_rng"])
    policy.reset()
    # Reuse the parent's compiled three-budget branch and exact prefix validator.
    # The router's stage_budget slot accepts a deterministic per-plan decision.
    policy._sr_router.reset(dict(arm="stage_budget"))
    policy._sr_episode = scene
    policy._sr_case = dict(arm="prelift150")
    policy._sr_control97 = control
    policy._sr_diverged = False
    policy._sr_learned = False
    policy._sr_plans = []
    policy._sr_stage_package = None
    policy._sr_controller = Window(spec["plans150"])
    policy._sr_observer = StageObserver(TASK)
    policy._sr_observer.reset()
    trace = RUNS/"episodes"/f"{scene:04}.plans.jsonl"
    trace.write_text("")
    video = RUNS/f"scene_{scene:02}.mp4"
    encoder = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo",
                                "-pixel_format","rgb24","-video_size",video_size,"-framerate","10",
                                "-i","-","-pix_fmt","yuv420p","-vcodec","libx264","-crf","23",str(video)],
                               stdin=subprocess.PIPE)
    env._set_eval_video_ffmpeg(encoder)
    print("START_SCENE", scene, spec["plans150"], flush=True)
    try:
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            policy.step(env, env.get_obs())
    finally:
        env._del_eval_video_ffmpeg()
    assert encoder.returncode == 0 and video.stat().st_size > 0
    plans = policy._sr_plans
    high = [i for i,p in enumerate(plans,1) if p["budget"] == 150]
    assert high == [i for i in spec["plans150"] if i <= len(plans)]
    for i, p in enumerate(plans,1):
        budget = 150 if i in spec["plans150"] else 97
        assert p["planning_index"] == i-1 and p["budget"] == p["layer_calls"] == budget
        assert p["mask_sha256"] == masks()[budget]["mask_sha256"]
        if i <= spec["plans150"][0]:
            assert p["prefix_matches_control97"] and p["prefix_checked"]
            assert p["prefix_action_checked"] == (i < spec["plans150"][0])
    assert len(plans) == policy.planning_calls and high
    success = bool(env.eval_success)
    result = dict(scene=scene,seed=pair["scene_seed"],success=success,steps=env.take_action_cnt,
                  replans=len(plans),step_limit=env.step_lim,baseline_success=control["success"],
                  baseline_steps=control["steps"],rescued=success and not control["success"],
                  lost=not success and control["success"],planned150=spec["plans150"],actual150=high,
                  trace=str(trace),trace_sha256=sha(trace),video=str(video),video_sha256=sha(video),
                  baseline_sha256=spec["baseline_sha256"],windows_sha256=sha(ROOT/"windows.json"))
    env.close_env(clear_cache=True)
    return result


def evaluate(task, env, args, policy, seed, video_size=None, **kwargs):
    assert task == TASK and video_size
    args["eval_mode"] = True
    env.test_num = 0
    env.suc = 0
    completed = []
    for spec in CASES:
        scene = spec["scene"]
        path = RUNS/f"scene_{scene:02}.json"
        if path.exists():
            result = json.loads(path.read_text())
            assert result["scene"] == scene and result["windows_sha256"] == sha(ROOT/"windows.json")
            assert sha(result["trace"]) == result["trace_sha256"] and sha(result["video"]) == result["video_sha256"]
        else:
            result = matched_rollout(env,args,policy,spec,video_size)
            write(path,result)
        completed.append(result)
        env.test_num = len(completed)
        env.suc = sum(r["success"] for r in completed)
        write(ROOT/"results.json",dict(completed=len(completed),target=len(CASES),
              fixed97_success=sum(r["baseline_success"] for r in completed),
              intervention_success=env.suc,rescued=sum(r["rescued"] for r in completed),
              lost=sum(r["lost"] for r in completed),scenes=completed))
        print("DONE_SCENE",scene,result["success"],flush=True)
    return seed, env.suc


if __name__ == "__main__":
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    print("DEVICE",torch.cuda.get_device_name(0),flush=True)
    driver.eval_policy = evaluate
    (RUNS/"episodes").mkdir(parents=True, exist_ok=True)
    cfg = json.loads((PARENT/"runs"/TASK/"search/config.json").read_text())
    cfg.update(eval_num_episodes=len(CASES),eval_output_dir=str(RUNS))
    driver.main(cfg)
